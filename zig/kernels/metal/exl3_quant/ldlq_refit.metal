// GPU refit statistics, row/col scaling, strip permutation, clip-guard, and g-search MSE kernels.

// Single-pass GPU refit stats [6, n] (num, den, w_hw, sig_sq, w_wh, wh_sq); b0=Hessian mode, TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_refit_col_stats(
    const device float* w_orig [[buffer(0)]],
    const device float* w_hat [[buffer(1)]],
    const device float* hw_hat [[buffer(2)]],
    const device float* hw [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant TfExl3qRefitArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint col = tg * 32u + lane;
  const bool col_ok = col < a.n;
  const bool has_h = (a.write_hat & 1u) != 0u;
  const uint k_lim = (a.k_orig > 0u && a.k_orig <= a.k) ? a.k_orig : a.k;

  float hi[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float lo[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (col_ok) {
    if (has_h) {
      const uint r0 = (sg * a.k) >> 3;
      const uint r1 = ((sg + 1u) * a.k) >> 3;
      const uint r_mid = min(r1, k_lim);
      for (uint r = r0; r < r_mid; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        const float hwh = hw_hat[idx];
        const float hwv = hw[idx];
        tf_exl3q_dd_add(hi[0], lo[0], wv * hwh);
        tf_exl3q_dd_add(hi[1], lo[1], hv * hwh);
        tf_exl3q_dd_add(hi[2], lo[2], wv * hwv);
        tf_exl3q_dd_add(hi[3], lo[3], wv * wv);
        tf_exl3q_dd_add(hi[4], lo[4], wv * hv);
        tf_exl3q_dd_add(hi[5], lo[5], hv * hv);
      }
      for (uint r = max(r0, k_lim); r < r1; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        const float hwh = hw_hat[idx];
        const float hwv = hw[idx];
        tf_exl3q_dd_add(hi[0], lo[0], wv * hwh);
        tf_exl3q_dd_add(hi[1], lo[1], hv * hwh);
        tf_exl3q_dd_add(hi[2], lo[2], wv * hwv);
      }
    } else {
      const uint r0 = (sg * k_lim) >> 3;
      const uint r1 = ((sg + 1u) * k_lim) >> 3;
      for (uint r = r0; r < r1; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        tf_exl3q_dd_add(hi[3], lo[3], wv * wv);
        tf_exl3q_dd_add(hi[4], lo[4], wv * hv);
        tf_exl3q_dd_add(hi[5], lo[5], hv * hv);
      }
      hi[0] = hi[4]; lo[0] = lo[4];
      hi[1] = hi[5]; lo[1] = lo[5];
      hi[2] = hi[3]; lo[2] = lo[3];
    }
  }

  threadgroup float tg_hi[8][6][32];
  threadgroup float tg_lo[8][6][32];
  #pragma unroll
  for (uint m = 0u; m < 6u; ++m) {
    tg_hi[sg][m][lane] = hi[m];
    tg_lo[sg][m][lane] = lo[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (col_ok && sg < 6u) {
    float s_hi = 0.0f;
    float s_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(s_hi, s_lo, tg_hi[s][sg][lane], tg_lo[s][sg][lane]);
    }
    out[ulong(sg) * ulong(a.n) + ulong(col)] = s_hi + s_lo;
  }
}

// Scales cols in-place: w_hat *= ratios (and hw_hat if b0 set); grid ((n+255)/256, (k+3)/4, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_scale_cols_inplace(
    device float* w_hat [[buffer(0)]],
    device float* hw_hat [[buffer(1)]],
    const device float* ratios [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint col = tg.x * 256u + tid;
  const uint r0 = tg.y * 4u;
  if (col >= a.n || r0 >= a.k) return;
  const float sc = ratios[col];
  if (sc == 1.0f) return;
  const bool do_hw = (a.write_hat & 1u) != 0u;
  const uint r1 = min(r0 + 4u, a.k);
  for (uint r = r0; r < r1; ++r) {
    const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
    w_hat[idx] *= sc;
    if (do_hw) hw_hat[idx] *= sc;
  }
}

// Scales rows in-place: w_hat[r, c] *= row_ratios[r] (float4); grid ((n+1023)/1024, k, 1), TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_scale_rows_inplace(
    device float* w_hat [[buffer(0)]],
    const device float* row_ratios [[buffer(1)]],
    constant TfExl3qRefitArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint r = tg.y;
  if (r >= a.k) return;
  const float sc = row_ratios[r];
  if (sc == 1.0f) return;
  const uint c4 = (tg.x * 256u + tid) * 4u;
  if (c4 >= a.n) return;
  device float* row = w_hat + ulong(r) * ulong(a.n);
  if (c4 + 4u <= a.n && ((a.n & 3u) == 0u)) {
    *(device float4*)(row + c4) *= sc;
  } else {
    const uint c_end = min(c4 + 4u, a.n);
    for (uint c = c4; c < c_end; ++c) row[c] *= sc;
  }
}

// Row dot products rhs[r] = sum_c hw[r, c] * w_hat[r, c] (48-bit compensated FP32); grid (k, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_suh_rhs_rows(
    const device float* hw [[buffer(0)]],
    const device float* w_hat [[buffer(1)]],
    device float* rhs [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint r = tg;
  if (r >= a.k) return;
  const device float* hw_r = hw + ulong(r) * ulong(a.n);
  const device float* wh_r = w_hat + ulong(r) * ulong(a.n);

  float hi = 0.0f;
  float lo = 0.0f;
  const uint n4 = a.n & ~3u;
  if ((a.n & 3u) == 0u) {
    for (uint c = tid * 4u; c < n4; c += 1024u) {
      const float4 p = (*(const device float4*)(hw_r + c)) * (*(const device float4*)(wh_r + c));
      tf_exl3q_dd_add(hi, lo, p.x);
      tf_exl3q_dd_add(hi, lo, p.y);
      tf_exl3q_dd_add(hi, lo, p.z);
      tf_exl3q_dd_add(hi, lo, p.w);
    }
  } else {
    for (uint c = tid; c < a.n; c += 256u) {
      tf_exl3q_dd_add(hi, lo, hw_r[c] * wh_r[c]);
    }
  }

  #pragma unroll
  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float o_hi = simd_shuffle_down(hi, off);
    const float o_lo = simd_shuffle_down(lo, off);
    tf_exl3q_dd_add_pair(hi, lo, o_hi, o_lo);
  }

  threadgroup float sg_hi[8];
  threadgroup float sg_lo[8];
  if (lane == 0u) {
    sg_hi[sg] = hi;
    sg_lo[sg] = lo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(t_hi, t_lo, sg_hi[s], sg_lo[s]);
    }
    rhs[r] = t_hi + t_lo;
  }
}

// Permutes 16-row strips of [k, n] (b0=0 gather, b0=1 scatter); grid ((n+31)/32, k/16, 1), TG=256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_perm_rows(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device uint* strip_perm [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint s = tg.y;
  const uint col = tg.x * 32u + lane;
  if (col >= a.n || s * 16u >= a.k) return;
  const uint p = strip_perm[s];
  if (p * 16u >= a.k) return;
  const bool invert = (a.write_hat & 1u) != 0u;
  const uint src_r0 = (invert ? s : p) * 16u;
  const uint dst_r0 = (invert ? p : s) * 16u;
  dst[ulong(dst_r0 + sg) * ulong(a.n) + ulong(col)] = src[ulong(src_r0 + sg) * ulong(a.n) + ulong(col)];
  dst[ulong(dst_r0 + sg + 8u) * ulong(a.n) + ulong(col)] = src[ulong(src_r0 + sg + 8u) * ulong(a.n) + ulong(col)];
}

// Fused per-128-col scaling, optional t_buf copy (b0), and 128x128 tile clip stats (b1); TG=128.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3q_scale_groups_copy(
    device float* w_rot [[buffer(0)]],
    device float* t_buf [[buffer(1)]],
    const device float* g_scales [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    device atomic_uint* clip_stats [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint col = g * 128u + tid;
  const uint r0 = tg.y * 128u;
  if (col >= a.n || r0 >= a.k) return;
  const float raw_g = g_scales[g];
  const float gv = isfinite(raw_g) ? raw_g : 1.0f;
  const bool do_scale = (gv != 1.0f);
  const bool do_copy = (a.write_hat & 1u) != 0u;
  const bool do_clip = (a.write_hat & 2u) != 0u;
  if (!do_scale && !do_copy && !do_clip) return;

  float max_a = 0.0f;
  float sum_sq = 0.0f;
  bool any_bad = false;
  const uint r1 = min(r0 + 128u, a.k);
  for (uint r = r0; r < r1; ++r) {
    const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
    const float v = do_scale ? (w_rot[idx] * gv) : w_rot[idx];
    if (do_scale) w_rot[idx] = v;
    if (do_copy) t_buf[idx] = v;
    if (do_clip) {
      if (!isfinite(v)) {
        any_bad = true;
      } else {
        const float av = fabs(v);
        max_a = max(max_a, av);
        sum_sq = fma(av, av, sum_sq);
      }
    }
  }
  if (!do_clip) return;

  threadgroup float tg_max[4];
  threadgroup float tg_sq[4];
  threadgroup uint tg_bad[4];
  float sm = simd_max(max_a);
  float ss = simd_sum(sum_sq);
  uint sb = simd_or(any_bad ? 1u : 0u);
  if (lane == 0u) {
    tg_max[sg] = sm;
    tg_sq[sg] = ss;
    tg_bad[sg] = sb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const bool bad = (tg_bad[0] | tg_bad[1] | tg_bad[2] | tg_bad[3]) != 0u;
    const float tile_max = bad ? INFINITY : max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    const float tot_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
    const float tile_rms = bad ? INFINITY : sqrt(tot_sq * (1.0f / 16384.0f));
    atomic_fetch_max_explicit(&clip_stats[2u * g], as_type<uint>(tile_max), memory_order_relaxed);
    atomic_fetch_max_explicit(&clip_stats[2u * g + 1u], as_type<uint>(tile_rms), memory_order_relaxed);
  }
}

// Weighted per-(cand, group) MSE into out_mse[n_cands * n_groups]; grid (n_cands*n_groups, 1, 1).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gsearch_mse(
    const device float* orig [[buffer(0)]],
    const device float* q_out [[buffer(1)]],
    const device float* tile_w [[buffer(2)]],
    const device float* inv_g [[buffer(3)]],
    device float* out_mse [[buffer(4)]],
    constant TfExl3qGsearchMseArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint flat = tg;
  const uint total = a.n_cands * a.n_groups;
  if (flat >= total || a.n_groups == 0u) return;
  const uint ci = flat / a.n_groups;
  const uint gi = flat - ci * a.n_groups;
  const float ig = inv_g[flat];
  const ulong q_base = ulong(ci) * 16ul * ulong(a.n_samp);
  const uint dr = tid >> 4;
  const uint dc = tid & 15u;

  float hi = 0.0f;
  float lo = 0.0f;
  for (uint j = 0u; j < a.m_per_g; ++j) {
    const uint ti = gi * a.m_per_g + j;
    const float tw = tile_w[ti];
    const ulong off = ulong(dr) * ulong(a.n_samp) + ulong(ti * 16u + dc);
    const float diff = orig[off] - q_out[q_base + off] * ig;
    tf_exl3q_dd_add(hi, lo, tw * (diff * diff));
  }

  #pragma unroll
  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float o_hi = simd_shuffle_down(hi, off);
    const float o_lo = simd_shuffle_down(lo, off);
    tf_exl3q_dd_add_pair(hi, lo, o_hi, o_lo);
  }

  threadgroup float sg_hi[8];
  threadgroup float sg_lo[8];
  if (lane == 0u) {
    sg_hi[sg] = hi;
    sg_lo[sg] = lo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(t_hi, t_lo, sg_hi[s], sg_lo[s]);
    }
    out_mse[flat] = t_hi + t_lo;
  }
}
