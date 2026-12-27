// Exact LBF11/BF16 suspect rescore, fail-closed full fallback, and finalize kernels.

// 6a. Exact LBF11 Rescore over compacted unique 32-row blocks.
extern "C" __global__ void __launch_bounds__(128) nc_hs_rescore_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const uint32_t* __restrict__ uni,
    const uint32_t* __restrict__ umask,
    const uint32_t* __restrict__ ucount_ptr,
    const float* __restrict__ inv_t_arr,
    const float* __restrict__ lo_scaled,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t sample_mode,
    uint32_t sample_cap,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_ids,
    float* __restrict__ sample_vals,
    uint32_t* __restrict__ sample_cnt,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  const uint32_t ucount = *ucount_ptr;
  if (blockIdx.x >= ucount) return;

  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = K >> 8;

  for (uint32_t idx = blockIdx.x; idx < ucount; idx += gridDim.x) {
    const uint32_t blk = uni[idx];
    const uint32_t mask = umask[idx];
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    // Process active rows in static chunks of up to 4 (zero local-memory stack frame).
    uint32_t rem_mask = mask;
    while (rem_mask != 0u) {
      uint32_t r_id[4];
      uint32_t cnt = 0u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (rem_mask != 0u) {
          const uint32_t r = __ffs(rem_mask) - 1u;
          r_id[c] = r;
          rem_mask &= (rem_mask - 1u);
          cnt += 1u;
        } else {
          r_id[c] = r_id[0];
        }
      }

      float bv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
      uint32_t bi[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

      for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
        const bool in_lo = (n < lo_N);
        const uint8_t* sm = in_lo ? sm_lo : sm_hi;
        const uint32_t* bp = in_lo ? bp_lo : bp_hi;
        const uint32_t* eo = in_lo ? eo_lo : eo_hi;
        const uint8_t* es = in_lo ? es_lo : es_hi;
        const uint32_t eb = in_lo ? eb_lo : eb_hi;
        const uint64_t b_base = static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * G;

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t g = 0u; g < G; ++g) {
          float w[8];
          hs_lbf11_decode8(sm, bp, eo, es, b_base + g, lane, lane_mask, eb, w);
#pragma unroll
          for (uint32_t c = 0u; c < 4u; ++c) {
            if (c < cnt) {
              const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r_id[c]) * x_stride);
              const uint4 xv = __ldg(xq + g * 32u + lane);
              acc[c] = hs_dot8_f(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w, acc[c]);
            }
          }
        }

#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt) {
            const float v = nc_warp_sum(acc[c]);
            if (lane == 0u) {
              const uint32_t r = r_id[c];
              if (!isfinite(v)) {
                atomicOr(&row_fallback[r], 1u);
                atomicOr(fallback_any, 1u);
              } else if (sample_mode == 0u) {
                if (hs_better(v, n, bv[c], bi[c])) { bv[c] = v; bi[c] = n; }
              } else {
                const float it = (inv_t_arr != nullptr) ? inv_t_arr[r] : 1.0f;
                if (__fmul_rn(v, it) >= lo_scaled[r]) {
                  const uint32_t pos = atomicAdd(&sample_cnt[r], 1u);
                  if (pos < sample_cap) {
                    const uint64_t dst = static_cast<uint64_t>(r) * sample_cap + pos;
                    sample_ids[dst] = n;
                    sample_vals[dst] = v;
                  } else {
                    atomicOr(&row_fallback[r], 1u);
                    atomicOr(fallback_any, 1u);
                  }
                }
              }
            }
          }
        }
      }

      if (sample_mode == 0u && lane == 0u) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt && bi[c] != 0xFFFFFFFFu) {
            atomicMax(&best_u64[r_id[c]], hs_pack_best(bv[c], bi[c]));
          }
        }
      }
    }
  }
}

// 6b. Exact BF16 Rescore over compacted unique 32-row blocks.
extern "C" __global__ void __launch_bounds__(128) nc_hs_rescore_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const uint32_t* __restrict__ uni,
    const uint32_t* __restrict__ umask,
    const uint32_t* __restrict__ ucount_ptr,
    const float* __restrict__ inv_t_arr,
    const float* __restrict__ lo_scaled,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t sample_mode,
    uint32_t sample_cap,
    unsigned long long* __restrict__ best_u64,
    uint32_t* __restrict__ sample_ids,
    float* __restrict__ sample_vals,
    uint32_t* __restrict__ sample_cnt,
    uint32_t* __restrict__ row_fallback,
    uint32_t* __restrict__ fallback_any) {
  const uint32_t ucount = *ucount_ptr;
  if (blockIdx.x >= ucount) return;

  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t G = K >> 8;

  for (uint32_t idx = blockIdx.x; idx < ucount; idx += gridDim.x) {
    const uint32_t blk = uni[idx];
    const uint32_t mask = umask[idx];
    const uint32_t row_beg = blk * kHsBlk;
    const uint32_t row_end = (row_beg + kHsBlk < V) ? (row_beg + kHsBlk) : V;

    uint32_t rem_mask = mask;
    while (rem_mask != 0u) {
      uint32_t r_id[4];
      uint32_t cnt = 0u;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        if (rem_mask != 0u) {
          const uint32_t r = __ffs(rem_mask) - 1u;
          r_id[c] = r;
          rem_mask &= (rem_mask - 1u);
          cnt += 1u;
        } else {
          r_id[c] = r_id[0];
        }
      }

      float bv[4] = { -INFINITY, -INFINITY, -INFINITY, -INFINITY };
      uint32_t bi[4] = { 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu };

      for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
        const bool in_lo = (n < lo_N);
        const __nv_bfloat16* wr = (in_lo ? w_lo : w_hi) + static_cast<uint64_t>(in_lo ? n : (n - lo_N)) * K;
        const uint4* wq = reinterpret_cast<const uint4*>(wr);

        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        if (K <= 768u) {
          const uint32_t blocks = K >> 3;
          if (lane < 8u) {
            for (uint32_t b = lane; b < blocks; b += 8u) {
              const uint4 wv = __ldg(wq + b);
#pragma unroll
              for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < cnt) {
                  const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r_id[c]) * x_stride);
                  acc[c] = hs_bf16_dot8(__ldg(xq + b), wv, acc[c]);
                }
              }
            }
          }
        } else {
          for (uint32_t g = 0u; g < G; ++g) {
            const uint32_t b = g * 32u + lane;
            const uint4 wv = __ldg(wq + b);
#pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
              if (c < cnt) {
                const uint4* xq = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r_id[c]) * x_stride);
                acc[c] = hs_bf16_dot8(__ldg(xq + b), wv, acc[c]);
              }
            }
          }
        }

#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt) {
            const float v = (K <= 768u) ? nc_tree8(acc[c]) : nc_warp_sum(acc[c]);
            if (lane == 0u) {
              const uint32_t r = r_id[c];
              if (!isfinite(v)) {
                atomicOr(&row_fallback[r], 1u);
                atomicOr(fallback_any, 1u);
              } else if (sample_mode == 0u) {
                if (hs_better(v, n, bv[c], bi[c])) { bv[c] = v; bi[c] = n; }
              } else {
                const float it = (inv_t_arr != nullptr) ? inv_t_arr[r] : 1.0f;
                if (__fmul_rn(v, it) >= lo_scaled[r]) {
                  const uint32_t pos = atomicAdd(&sample_cnt[r], 1u);
                  if (pos < sample_cap) {
                    const uint64_t dst = static_cast<uint64_t>(r) * sample_cap + pos;
                    sample_ids[dst] = n;
                    sample_vals[dst] = v;
                  } else {
                    atomicOr(&row_fallback[r], 1u);
                    atomicOr(fallback_any, 1u);
                  }
                }
              }
            }
          }
        }
      }

      if (sample_mode == 0u && lane == 0u) {
#pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
          if (c < cnt && bi[c] != 0xFFFFFFFFu) {
            atomicMax(&best_u64[r_id[c]], hs_pack_best(bv[c], bi[c]));
          }
        }
      }
    }
  }
}

// 7a. Fixed-shape CUDA-graph-safe fail-closed LBF11 greedy fallback (no-op in ~1.5 us when *fallback_any == 0).
extern "C" __global__ void __launch_bounds__(128) nc_hs_fallback_lbf11(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm_lo, const uint32_t* __restrict__ bp_lo,
    const uint32_t* __restrict__ eo_lo, const uint8_t* __restrict__ es_lo, uint32_t eb_lo, uint32_t lo_N,
    const uint8_t* __restrict__ sm_hi, const uint32_t* __restrict__ bp_hi,
    const uint32_t* __restrict__ eo_hi, const uint8_t* __restrict__ es_hi, uint32_t eb_hi,
    const uint32_t* __restrict__ fallback_any,
    const uint32_t* __restrict__ row_fallback,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    HsPartOut* __restrict__ parts) {
  if (*fallback_any == 0u) return;
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = K >> 8;

  const uint32_t blk_rows = (V + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < V) ? (row_beg + blk_rows) : V;

  for (uint32_t r = 0u; r < rows; ++r) {
    if (row_fallback[r] == 0u) continue;
    const __nv_bfloat16* xr = X + static_cast<uint64_t>(r) * x_stride;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
      const float v = hs_exact_lbf11_row(
          xr, sm_lo, bp_lo, eo_lo, es_lo, eb_lo, lo_N,
          sm_hi, bp_hi, eo_hi, es_hi, eb_hi, n, G, lane, lane_mask);
      if (lane == 0u && hs_better(v, n, bv, bi)) { bv = v; bi = n; }
    }
    if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
    __syncthreads();
    if (tid == 0u) {
      float rv = s_bv[0];
      uint32_t ri = s_bi[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
      }
      parts[static_cast<uint64_t>(r) * gridDim.x + blockIdx.x] = { rv, ri };
    }
    __syncthreads();
  }
}

// 7b. Fixed-shape CUDA-graph-safe fail-closed BF16 greedy fallback (no-op when *fallback_any == 0).
extern "C" __global__ void __launch_bounds__(128) nc_hs_fallback_bf16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ w_lo, uint32_t lo_N,
    const __nv_bfloat16* __restrict__ w_hi,
    const uint32_t* __restrict__ fallback_any,
    const uint32_t* __restrict__ row_fallback,
    uint32_t V,
    uint32_t K,
    uint32_t x_stride,
    uint32_t rows,
    HsPartOut* __restrict__ parts) {
  if (*fallback_any == 0u) return;
  __shared__ float s_bv[4];
  __shared__ uint32_t s_bi[4];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;

  const uint32_t blk_rows = (V + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < V) ? (row_beg + blk_rows) : V;

  for (uint32_t r = 0u; r < rows; ++r) {
    if (row_fallback[r] == 0u) continue;
    const __nv_bfloat16* xr = X + static_cast<uint64_t>(r) * x_stride;
    float bv = -INFINITY;
    uint32_t bi = 0xFFFFFFFFu;
    for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
      const float v = hs_exact_bf16_row(xr, w_lo, lo_N, w_hi, n, K, lane);
      if (lane == 0u && hs_better(v, n, bv, bi)) { bv = v; bi = n; }
    }
    if (lane == 0u) { s_bv[sg] = bv; s_bi[sg] = bi; }
    __syncthreads();
    if (tid == 0u) {
      float rv = s_bv[0];
      uint32_t ri = s_bi[0];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (hs_better(s_bv[w], s_bi[w], rv, ri)) { rv = s_bv[w]; ri = s_bi[w]; }
      }
      parts[static_cast<uint64_t>(r) * gridDim.x + blockIdx.x] = { rv, ri };
    }
    __syncthreads();
  }
}

// 8. Finalize greedy winning token (and optional winning logit) from screened best_u64 or fallback parts.
extern "C" __global__ void __launch_bounds__(256) nc_hs_finalize(
    const unsigned long long* __restrict__ best_u64,
    const uint32_t* __restrict__ row_fallback,
    const HsPartOut* __restrict__ parts,
    uint32_t n_parts,
    uint32_t rows,
    uint32_t* __restrict__ out_tok,
    float* __restrict__ out_val) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const uint32_t tid = threadIdx.x;

  if (row_fallback[r] == 0u) {
    if (tid == 0u) {
      const unsigned long long key = best_u64[r];
      out_tok[r] = hs_unpack_id(key);
      if (out_val != nullptr) out_val[r] = hs_unpack_val(key);
    }
    return;
  }

  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const HsPartOut* rp = parts + static_cast<uint64_t>(r) * n_parts;
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < n_parts; i += 256u) {
    const HsPartOut p = rp[i];
    if (hs_better(p.val, p.idx, bv, bi)) { bv = p.val; bi = p.idx; }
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
    out_tok[r] = (ri == 0xFFFFFFFFu) ? 0u : ri;
    if (out_val != nullptr) out_val[r] = rv;
  }
}
