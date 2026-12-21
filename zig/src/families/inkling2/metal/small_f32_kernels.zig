//! Metal kernel sources for Inkling 2 Small M5+ NAX logits, NAX router, fast top-k, and fused AR+RMSNorm.

pub const dense_f32_suffix =
    \\
    \\inline float ink2s_nax_cap30(float dot) {
    \\  const float x = float(bfloat(dot));
    \\  return 30.0f * precise::tanh(precise::divide(x, 30.0f));
    \\}
    \\
    \\template <uint BANDS, bool ROWS1, bool CAP30>
    \\inline void ink2_small_f32_core(device const bfloat* X, device const bfloat* W, device float* Y,
    \\                                uint rows, uint n, uint k, uint ldy, uint tg_row, uint tg_col,
    \\                                uint sg, uint lane, threadgroup float* part) {
    \\  const uint r_base = ROWS1 ? tg_row : 16u * BANDS * tg_row;
    \\  const uint col0 = 32u * tg_col;
    \\  if (r_base >= rows || col0 >= n) return;
    \\  const uint steps = k / 128u;
    \\  if (steps == 0u) return;
    \\  const uint rows_rem = ROWS1 ? 1u : min(rows - r_base, 16u * BANDS);
    \\  const uint n_rem = min(n - col0, 32u);
    \\  const uint n_bands = (BANDS == 1u) ? 1u : (rows_rem + 15u) / 16u;
    \\  const bool full_n = n_rem == 32u;
    \\  const bool full_n0 = n_rem >= 16u;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const bool row0_lane = home.y == 0;
    \\  device const bfloat* Xr = X + ulong(r_base) * k;
    \\  device const bfloat* Wc = W + ulong(col0) * k;
    \\  device float* Yr = Y + ulong(r_base) * ldy + col0;
    \\  tfp::frag<float> lo[BANDS], hi[BANDS];
    \\  TF_UNROLL
    \\  for (uint bb = 0u; bb < BANDS; ++bb) { lo[bb] = tfp::frag<float>(0.0f); hi[bb] = tfp::frag<float>(0.0f); }
    \\  for (uint b = sg * steps; b < (sg + 1u) * steps; ++b) {
    \\    const int k_off = int(16u * b);
    \\    tfp::frag<bfloat> b0, b1;
    \\    if (full_n) {
    \\      tfp::frag_get(b0, Wc, int(k), 0, k_off, home);
    \\      tfp::frag_get(b1, Wc, int(k), 16, k_off, home);
    \\    } else if (full_n0) {
    \\      tfp::frag_get(b0, Wc, int(k), 0, k_off, home);
    \\      tfp::frag_get_in(b1, Wc, int(k), 16, k_off, home, int(n_rem), int(k));
    \\    } else {
    \\      tfp::frag_get_in(b0, Wc, int(k), 0, k_off, home, int(n_rem), int(k));
    \\      b1 = tfp::frag<bfloat>(bfloat(0.0f));
    \\    }
    \\    if (ROWS1) {
    \\      tfp::frag<bfloat> fa = tfp::frag<bfloat>(bfloat(0.0f));
    \\      if (row0_lane) { TF_UNROLL for (short e = 0; e < 4; ++e) fa[e] = Xr[k_off + home.x + e]; }
    \\      ink2_mma(lo[0], hi[0], fa, b0, b1);
    \\    } else {
    \\      TF_UNROLL
    \\      for (uint bb = 0u; bb < BANDS; ++bb) {
    \\        if (BANDS == 1u || bb < n_bands) {
    \\          const int r_off = int(16u * bb);
    \\          tfp::frag<bfloat> fa;
    \\          if (16u * (bb + 1u) <= rows_rem) tfp::frag_get(fa, Xr, int(k), r_off, k_off, home);
    \\          else tfp::frag_get_in(fa, Xr, int(k), r_off, k_off, home, int(rows_rem), int(k));
    \\          ink2_mma(lo[bb], hi[bb], fa, b0, b1);
    \\        }
    \\      }
    \\    }
    \\  }
    \\  if (ROWS1) {
    \\    if (row0_lane) { TF_UNROLL for (uint e = 0u; e < 4u; ++e) { part[sg * 32u + uint(home.x) + e] = lo[0][e]; part[sg * 32u + 16u + uint(home.x) + e] = hi[0][e]; } }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u && row0_lane) {
    \\      TF_UNROLL for (uint e = 0u; e < 4u; ++e) {
    \\        for (uint o = 1u; o < 8u; ++o) { lo[0][e] += part[o * 32u + uint(home.x) + e]; hi[0][e] += part[o * 32u + 16u + uint(home.x) + e]; }
    \\        const uint c0 = uint(home.x) + e, c1 = 16u + c0;
    \\        if (full_n || c0 < n_rem) Yr[c0] = CAP30 ? ink2s_nax_cap30(lo[0][e]) : lo[0][e];
    \\        if (full_n || c1 < n_rem) Yr[c1] = CAP30 ? ink2s_nax_cap30(hi[0][e]) : hi[0][e];
    \\      }
    \\    }
    \\    return;
    \\  }
    \\  TF_UNROLL for (uint bb = 0u; bb < BANDS; ++bb) if (BANDS == 1u || bb < n_bands) {
    \\    const uint r_off = 16u * bb;
    \\    ink2_part_put(part, lo[bb], hi[bb], sg, lane);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0u) {
    \\      ink2_part_sum(part, lo[bb], hi[bb], lane);
    \\      TF_UNROLL for (uint e = 0u; e < 8u; ++e) {
    \\        const uint rr = r_off + uint(home.y) + (e >> 2) * 8u, c0 = uint(home.x) + (e & 3u), c1 = 16u + c0;
    \\        if (rr < rows_rem) {
    \\          if (full_n || c0 < n_rem) Yr[ulong(rr) * ldy + c0] = CAP30 ? ink2s_nax_cap30(lo[bb][e]) : lo[bb][e];
    \\          if (full_n || c1 < n_rem) Yr[ulong(rr) * ldy + c1] = CAP30 ? ink2s_nax_cap30(hi[bb][e]) : hi[bb][e];
    \\        }
    \\      }
    \\    }
    \\    if (BANDS > 1u && bb + 1u < n_bands) threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\}
    \\
    \\#define SMALL_F32_K(NAME, BANDS, R1, CAP, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]], \
    \\    constant Ink2DenseArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]], \
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) { \
    \\  threadgroup float part[NP]; \
    \\  ink2_small_f32_core<BANDS, R1, CAP>(X, W, Y, a.rows, a.n, a.k, a.ldy, tg.y, tg.x, sg, lane, part); \
    \\}
    \\SMALL_F32_K(tf_ink2_small_logits_units_1, 1u, true, true, 256)
    \\SMALL_F32_K(tf_ink2_small_logits_units_16, 1u, false, true, 4096)
    \\SMALL_F32_K(tf_ink2_small_router_f32_1, 1u, true, false, 256)
    \\SMALL_F32_K(tf_ink2_small_router_f32_16, 1u, false, false, 4096)
    \\SMALL_F32_K(tf_ink2_small_router_f32_64, 4u, false, false, 4096)
    \\#undef SMALL_F32_K
    \\
    \\// High-occupancy decode router GEMV (rows <= 16: 48 x rows TGs, 1 SG/expert, vectorized bfloat4 dots, 0 barriers).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_router_decode(
    \\    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* Y [[buffer(2)]],
    \\    constant Ink2DenseArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint e = tg.x * 8u + sg, row = tg.y;
    \\  if (e >= a.n || row >= a.rows) return;
    \\  const device bfloat* xr = X + ulong(row) * a.k;
    \\  const device bfloat* we = W + ulong(e) * a.k;
    \\  float acc = 0.0f;
    \\  for (uint d = lane * 8u; d < a.k; d += 256u) {
    \\    acc += dot(float4(*(const device bfloat4*)(xr + d)), float4(*(const device bfloat4*)(we + d))) +
    \\           dot(float4(*(const device bfloat4*)(xr + d + 4u)), float4(*(const device bfloat4*)(we + d + 4u)));
    \\  }
    \\  const float tot = simd_sum(acc);
    \\  if (lane == 0u) Y[ulong(row) * a.ldy + e] = tot;
    \\}
    \\
    \\// 1-barrier parallel top-8 router (each of 8 SGs extracts local top-8 of 48 experts -> SG0 merges 64 in registers).
    \\struct Ink2SmallTopkArgs { uint rows; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_router_topk(
    \\    const device float* logits [[buffer(0)]], const device float* bias [[buffer(1)]],
    \\    device uint* ids [[buffer(2)]], device float* weights [[buffer(3)]],
    \\    constant Ink2SmallTopkArgs& a [[buffer(4)]], uint t [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    \\    uint row [[threadgroup_position_in_grid]]) {
    \\  if (row >= a.rows) return;
    \\  const uint e0 = sg * 48u + lane, e1 = e0 + 32u;
    \\  const float x0 = logits[ulong(row) * 384u + e0];
    \\  const float ex0 = precise::exp(-fabs(x0));
    \\  const float s0 = x0 < 0.0f ? precise::divide(ex0, 1.0f + ex0) : precise::divide(1.0f, 1.0f + ex0);
    \\  float k0 = s0 + bias[e0];
    \\  float s1 = 0.0f, k1 = -INFINITY;
    \\  if (lane < 16u) {
    \\    const float x1 = logits[ulong(row) * 384u + e1];
    \\    const float ex1 = precise::exp(-fabs(x1));
    \\    s1 = x1 < 0.0f ? precise::divide(ex1, 1.0f + ex1) : precise::divide(1.0f, 1.0f + ex1);
    \\    k1 = s1 + bias[e1];
    \\  }
    \\  threadgroup float cand_k[64], cand_s[64];
    \\  threadgroup uint cand_i[64], sg_nan[8];
    \\  const bool nan_sg = simd_any(isnan(k0) || (lane < 16u && isnan(k1)));
    \\  if (lane == 0u) sg_nan[sg] = nan_sg ? 1u : 0u;
    \\  if (!nan_sg) {
    \\    for (uint p = 0u; p < 8u; ++p) {
    \\      const bool use1 = (k1 > k0);
    \\      const float bv = use1 ? k1 : k0;
    \\      const uint bi = use1 ? e1 : e0;
    \\      const float sm = simd_max(bv);
    \\      const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
    \\      if (e0 == si) { cand_k[sg * 8u + p] = k0; cand_s[sg * 8u + p] = s0; cand_i[sg * 8u + p] = e0; k0 = -INFINITY; }
    \\      else if (lane < 16u && e1 == si) { cand_k[sg * 8u + p] = k1; cand_s[sg * 8u + p] = s1; cand_i[sg * 8u + p] = e1; k1 = -INFINITY; }
    \\    }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (sg != 0u) return;
    \\  const bool any_nan = (sg_nan[0] | sg_nan[1] | sg_nan[2] | sg_nan[3] | sg_nan[4] | sg_nan[5] | sg_nan[6] | sg_nan[7]) != 0u;
    \\  uint picked[8]; float chosen[8];
    \\  if (any_nan) {
    \\    if (lane == 0u) {
    \\      for (uint j = 0u; j < 8u; ++j) {
    \\        uint best = 384u; float bk = 0.0f, bs = 0.0f;
    \\        for (uint e = 0u; e < 384u; ++e) {
    \\          bool dup = false;
    \\          for (uint p = 0u; p < j; ++p) if (picked[p] == e) dup = true;
    \\          if (dup) continue;
    \\          const float x = logits[ulong(row) * 384u + e];
    \\          const float ex = precise::exp(-fabs(x));
    \\          const float sc = x < 0.0f ? precise::divide(ex, 1.0f + ex) : precise::divide(1.0f, 1.0f + ex);
    \\          const float ky = sc + bias[e];
    \\          if (best == 384u || ky > bk) { best = e; bk = ky; bs = sc; }
    \\        }
    \\        picked[j] = best; chosen[j] = bs;
    \\      }
    \\    }
    \\  } else {
    \\    float mk0 = cand_k[lane], ms0 = cand_s[lane], mk1 = cand_k[lane + 32u], ms1 = cand_s[lane + 32u];
    \\    uint mi0 = cand_i[lane], mi1 = cand_i[lane + 32u];
    \\    for (uint p = 0u; p < 8u; ++p) {
    \\      const bool use1 = (mk1 > mk0) || (mk1 == mk0 && mi1 < mi0);
    \\      const float bv = use1 ? mk1 : mk0;
    \\      const uint bi = use1 ? mi1 : mi0;
    \\      const float sm = simd_max(bv);
    \\      const uint si = simd_min((bv == sm) ? bi : 0xffffffffu);
    \\      float ws = 0.0f;
    \\      if (mi0 == si && mk0 == sm) { ws = ms0; mk0 = -INFINITY; }
    \\      else if (mi1 == si && mk1 == sm) { ws = ms1; mk1 = -INFINITY; }
    \\      picked[p] = si; chosen[p] = simd_sum(ws);
    \\    }
    \\  }
    \\  if (lane == 0u) {
    \\    for (uint i = 1u; i < 8u; ++i) {
    \\      const uint pi = picked[i]; const float ci = chosen[i]; uint j = i;
    \\      while (j > 0u && picked[j - 1u] > pi) { picked[j] = picked[j - 1u]; chosen[j] = chosen[j - 1u]; --j; }
    \\      picked[j] = pi; chosen[j] = ci;
    \\    }
    \\    float den = 1e-20f;
    \\    for (uint j = 0u; j < 8u; ++j) den += chosen[j];
    \\    for (uint j = 0u; j < 8u; ++j) { ids[row * 8u + j] = picked[j]; weights[row * 8u + j] = precise::divide(chosen[j], den) * 8.0f; }
    \\  }
    \\}
    \\
    \\// Fused vectorized 2-pass AR + RMSNorm (H=4608, 192 threads x 6 float4/bfloat4 per thread).
    \\struct Ink2SmallArNormArgs { uint sources, rows, blocks_stride, partial_stride; };
    \\[[kernel, max_total_threads_per_threadgroup(192)]] void tf_ink2_small_ar_norm(
    \\    const device bfloat* blocks_base [[buffer(0)]], const device float* partial_base [[buffer(1)]],
    \\    const device float* query [[buffer(2)]], const device bfloat* norm_w [[buffer(3)]],
    \\    device bfloat* out_base [[buffer(4)]], constant Ink2SmallArNormArgs& a [[buffer(5)]],
    \\    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]], uint row [[threadgroup_position_in_grid]]) {
    \\  if (row >= a.rows || a.sources == 0u || a.sources > 9u) return;
    \\  const device bfloat* blocks = blocks_base + ulong(row) * a.blocks_stride;
    \\  const device float* partial = partial_base + ulong(row) * a.partial_stride;
    \\  device bfloat* out = out_base + ulong(row) * 4608u;
    \\  threadgroup float red_ss[54], red_dp[54], means[9], eff[9], norm_inv;
    \\  float4 qv[6], pv[6];
    \\  TF_UNROLL for (uint j = 0u; j < 6u; ++j) {
    \\    const uint d = (t + 192u * j) << 2u;
    \\    qv[j] = *(const device float4*)(query + d); pv[j] = *(const device float4*)(partial + d);
    \\  }
    \\  for (uint s = 0u; s < a.sources; ++s) {
    \\    float ss = 0.0f, dp = 0.0f;
    \\    if (s + 1u == a.sources) {
    \\      TF_UNROLL for (uint j = 0u; j < 6u; ++j) { ss += dot(pv[j], pv[j]); dp += dot(qv[j], pv[j]); }
    \\    } else {
    \\      const device bfloat* blk = blocks + ulong(s) * 4608u;
    \\      TF_UNROLL for (uint j = 0u; j < 6u; ++j) {
    \\        const float4 x = float4(*(const device bfloat4*)(blk + ((t + 192u * j) << 2u)));
    \\        ss += dot(x, x); dp += dot(qv[j], x);
    \\      }
    \\    }
    \\    const float rss = simd_sum(ss), rdp = simd_sum(dp);
    \\    if (lane == 0u) { red_ss[s * 6u + sg] = rss; red_dp[s * 6u + sg] = rdp; }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t == 0u) {
    \\    float peak = -INFINITY, den = 0.0f;
    \\    for (uint s = 0u; s < a.sources; ++s) {
    \\      float ss = 0.0f, dp = 0.0f;
    \\      for (uint k = 0u; k < 6u; ++k) { ss += red_ss[s * 6u + k]; dp += red_dp[s * 6u + k]; }
    \\      means[s] = precise::rsqrt(precise::divide(ss, 4608.0f) + 1e-6f);
    \\      eff[s] = (dp * means[s]) * 0x1.e2b7dep-7f; peak = max(peak, eff[s]);
    \\    }
    \\    for (uint s = 0u; s < a.sources; ++s) { eff[s] = precise::exp(eff[s] - peak); den += eff[s]; }
    \\    for (uint s = 0u; s < a.sources; ++s) eff[s] = precise::divide(eff[s], den) * means[s];
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  float4 y[6];
    \\  const float cp = eff[a.sources - 1u];
    \\  TF_UNROLL for (uint j = 0u; j < 6u; ++j) y[j] = cp * pv[j];
    \\  for (uint s = 0u; s + 1u < a.sources; ++s) {
    \\    const float c = eff[s]; const device bfloat* blk = blocks + ulong(s) * 4608u;
    \\    TF_UNROLL for (uint j = 0u; j < 6u; ++j) y[j] = fma(c, float4(*(const device bfloat4*)(blk + ((t + 192u * j) << 2u))), y[j]);
    \\  }
    \\  float yss = 0.0f;
    \\  TF_UNROLL for (uint j = 0u; j < 6u; ++j) yss += dot(y[j], y[j]);
    \\  const float ryss = simd_sum(yss);
    \\  if (lane == 0u) red_ss[sg] = ryss;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (t == 0u) { float tot = 0.0f; for (uint k = 0u; k < 6u; ++k) tot += red_ss[k]; norm_inv = precise::rsqrt(tot / 4608.0f + 1e-6f); }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float ninv = norm_inv;
    \\  TF_UNROLL for (uint j = 0u; j < 6u; ++j) { const uint d = (t + 192u * j) << 2u; *(device bfloat4*)(out + d) = bfloat4(float4(*(const device bfloat4*)(norm_w + d)) * (y[j] * ninv)); }
    \\}
    \\
    \\// SK=1 12KB TG-staged 2D-tiled 64x128 BF16 NAX prefill GEMM (K-step=32, 8 SGs: 2x4 tiles of 32x32).
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_dense_prefill(
    \\    device const bfloat* X [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* Y [[buffer(2)]],
    \\    constant Ink2DenseArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  threadgroup bfloat sh_x[64][32];
    \\  threadgroup bfloat sh_w[128][32];
    \\  const uint sg_r = sg >> 2, sg_c = sg & 3u;
    \\  const uint r_tg = 64u * tg.y, c_tg = 128u * tg.x;
    \\  const uint r_base = r_tg + 32u * sg_r, col0 = c_tg + 32u * sg_c;
    \\  const bool sg_live = r_base < a.rows && col0 < a.n;
    \\  const uint rows_rem = r_base < a.rows ? min(a.rows - r_base, 32u) : 0u;
    \\  const uint n_rem = col0 < a.n ? min(a.n - col0, 32u) : 0u;
    \\  const bool has1 = rows_rem > 16u, full_n = n_rem == 32u;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y);
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\  auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                             metal::remove_addrspace_t<decltype(right)>, float>();
    \\  auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                             metal::remove_addrspace_t<decltype(right)>, float>();
    \\  TF_UNROLL for (short e = 0; e < 16; ++e) { acc0[e] = 0.0f; acc1[e] = 0.0f; }
    \\  const uint xr0 = t >> 3, xc0 = (t & 7u) << 2;
    \\  const uint xb = 32u * sg_r, wb = 32u * sg_c;
    \\  for (uint k_base = 0u; k_base < a.k; k_base += 32u) {
    \\    TF_UNROLL for (uint u = 0u; u < 2u; ++u) {
    \\      const uint rl = xr0 + 32u * u, gr = r_tg + rl;
    \\      *(threadgroup bfloat4*)(&sh_x[rl][xc0]) = (gr < a.rows) ? *(device const bfloat4*)(X + ulong(gr) * a.k + k_base + xc0) : bfloat4(bfloat(0.0f));
    \\    }
    \\    TF_UNROLL for (uint u = 0u; u < 4u; ++u) {
    \\      const uint nl = xr0 + 32u * u, gn = c_tg + nl;
    \\      *(threadgroup bfloat4*)(&sh_w[nl][xc0]) = (gn < a.n) ? *(device const bfloat4*)(W + ulong(gn) * a.k + k_base + xc0) : bfloat4(bfloat(0.0f));
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg_live) {
    \\      TF_UNROLL for (uint kk = 0u; kk < 32u; kk += 16u) {
    \\        const bfloat4 v0 = *(threadgroup const bfloat4*)(&sh_w[wb + hy][kk + hx]);
    \\        const bfloat4 v1 = *(threadgroup const bfloat4*)(&sh_w[wb + 8u + hy][kk + hx]);
    \\        const bfloat4 v2 = *(threadgroup const bfloat4*)(&sh_w[wb + 16u + hy][kk + hx]);
    \\        const bfloat4 v3 = *(threadgroup const bfloat4*)(&sh_w[wb + 24u + hy][kk + hx]);
    \\        right[0] = v0[0]; right[1] = v0[1]; right[2] = v0[2]; right[3] = v0[3];
    \\        right[4] = v1[0]; right[5] = v1[1]; right[6] = v1[2]; right[7] = v1[3];
    \\        right[8] = v2[0]; right[9] = v2[1]; right[10] = v2[2]; right[11] = v2[3];
    \\        right[12] = v3[0]; right[13] = v3[1]; right[14] = v3[2]; right[15] = v3[3];
    \\        const bfloat4 x0 = *(threadgroup const bfloat4*)(&sh_x[xb + hy][kk + hx]);
    \\        const bfloat4 x1 = *(threadgroup const bfloat4*)(&sh_x[xb + 8u + hy][kk + hx]);
    \\        left[0] = x0[0]; left[1] = x0[1]; left[2] = x0[2]; left[3] = x0[3];
    \\        left[4] = x1[0]; left[5] = x1[1]; left[6] = x1[2]; left[7] = x1[3];
    \\        op.run(left, right, acc0);
    \\        if (has1) {
    \\          const bfloat4 x2 = *(threadgroup const bfloat4*)(&sh_x[xb + 16u + hy][kk + hx]);
    \\          const bfloat4 x3 = *(threadgroup const bfloat4*)(&sh_x[xb + 24u + hy][kk + hx]);
    \\          left[0] = x2[0]; left[1] = x2[1]; left[2] = x2[2]; left[3] = x2[3];
    \\          left[4] = x3[0]; left[5] = x3[1]; left[6] = x3[2]; left[7] = x3[3];
    \\          op.run(left, right, acc1);
    \\        }
    \\      }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (!sg_live) return;
    \\  device bfloat* Yr = Y + ulong(r_base) * a.ldy + col0;
    \\#define SMALL_DPF_ROW(LIVE, RR, A0, A1, A2, A3, B0, B1, B2, B3) \
    \\  if (LIVE) { \
    \\    device bfloat* dst = Yr + ulong(RR) * a.ldy; \
    \\    if (full_n) { \
    \\      *(device bfloat4*)(dst + hx) = bfloat4(bfloat(A0), bfloat(A1), bfloat(A2), bfloat(A3)); \
    \\      *(device bfloat4*)(dst + 16u + hx) = bfloat4(bfloat(B0), bfloat(B1), bfloat(B2), bfloat(B3)); \
    \\    } else { \
    \\      const float lo4[4] = {A0, A1, A2, A3}; \
    \\      const float hi4[4] = {B0, B1, B2, B3}; \
    \\      TF_UNROLL for (uint e = 0u; e < 4u; ++e) { \
    \\        if (hx + e < n_rem) dst[hx + e] = bfloat(lo4[e]); \
    \\        if (16u + hx + e < n_rem) dst[16u + hx + e] = bfloat(hi4[e]); \
    \\      } \
    \\    } \
    \\  }
    \\  SMALL_DPF_ROW(hy < rows_rem, hy, acc0[0], acc0[1], acc0[2], acc0[3], acc0[8], acc0[9], acc0[10], acc0[11]);
    \\  SMALL_DPF_ROW(hy + 8u < rows_rem, hy + 8u, acc0[4], acc0[5], acc0[6], acc0[7], acc0[12], acc0[13], acc0[14], acc0[15]);
    \\  if (has1) {
    \\    SMALL_DPF_ROW(hy + 16u < rows_rem, hy + 16u, acc1[0], acc1[1], acc1[2], acc1[3], acc1[8], acc1[9], acc1[10], acc1[11]);
    \\    SMALL_DPF_ROW(hy + 24u < rows_rem, hy + 24u, acc1[4], acc1[5], acc1[6], acc1[7], acc1[12], acc1[13], acc1[14], acc1[15]);
    \\  }
    \\#undef SMALL_DPF_ROW
    \\}
    \\
    \\// 96-TG bfloat4-vectorized Small DSpark kappa directly from row-major rnn [768, 9728] (col_off=512, 0 barriers).
    \\struct Ink2SmallKappaArgs { uint rows, stride_s, row_off, streams; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_dspark_kappa_fast(
    \\    const device bfloat* y [[buffer(0)]], const device bfloat* f0 [[buffer(1)]],
    \\    const device bfloat* f1 [[buffer(2)]], const device bfloat* f2 [[buffer(3)]],
    \\    const device bfloat* f3 [[buffer(4)]], const device bfloat* f4 [[buffer(5)]],
    \\    const device bfloat* f5 [[buffer(6)]], const device bfloat* f6 [[buffer(7)]],
    \\    const device bfloat* f7 [[buffer(8)]], const device bfloat* w_rnn [[buffer(9)]],
    \\    const device bfloat* bias [[buffer(10)]], device float* out [[buffer(11)]],
    \\    constant Ink2SmallKappaArgs& a [[buffer(12)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint ch = tg.x * 8u + sg, s = tg.y;
    \\  if (ch >= 768u || s >= a.streams || a.rows > 7u || a.streams > 8u) return;
    \\  const device bfloat* f = s == 0u ? f0 : s == 1u ? f1 : s == 2u ? f2 : s == 3u ? f3 : s == 4u ? f4 : s == 5u ? f5 : s == 6u ? f6 : f7;
    \\  const device bfloat* ys = y + ulong(s * a.stride_s + a.row_off) * 4608u;
    \\  const device bfloat* wy = w_rnn + ulong(ch) * 9728u + 512u;
    \\  const device bfloat* wf = wy + 4608u;
    \\  float sy[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    \\  float sf = 0.0f;
    \\  for (uint d = lane * 8u; d < 4608u; d += 256u) {
    \\    const float4 wy0 = float4(*(const device bfloat4*)(wy + d));
    \\    const float4 wy1 = float4(*(const device bfloat4*)(wy + d + 4u));
    \\    for (uint r = 0u; r < a.rows; ++r) {
    \\      const device bfloat* yr = ys + ulong(r) * 4608u + d;
    \\      sy[r] += dot(float4(*(const device bfloat4*)yr), wy0) + dot(float4(*(const device bfloat4*)(yr + 4u)), wy1);
    \\    }
    \\    sf += dot(float4(*(const device bfloat4*)(f + d)), float4(*(const device bfloat4*)(wf + d))) +
    \\          dot(float4(*(const device bfloat4*)(f + d + 4u)), float4(*(const device bfloat4*)(wf + d + 4u)));
    \\  }
    \\  const float tot_f = simd_sum(sf) + float(bias[ch]);
    \\  for (uint r = 0u; r < a.rows; ++r) {
    \\    const float tot_y = simd_sum(sy[r]);
    \\    if (lane == 0u) out[ulong(r * a.streams + s) * 768u + ch] = tot_y + tot_f;
    \\  }
    \\}
    \\
    \\// Zero-barrier 2-head/SG decode attention (24 groups/row, low register pressure, 3x parallelism vs gqa6).
    \\struct Ink2SmallSeg { int row0, n, p0, pad; long off; };
    \\struct Ink2SmallAttnArgs { uint heads, kv_heads, ring, window, chunk, c0, chunks; float scale; };
    \\[[kernel, max_total_threads_per_threadgroup(32)]] void tf_ink2_small_attn_gqa2(
    \\    const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    \\    const device bfloat* vc [[buffer(2)]], const device bfloat* rel [[buffer(3)]],
    \\    const device bfloat* proj [[buffer(4)]], const device Ink2SmallSeg* segs [[buffer(5)]],
    \\    device float* part_o [[buffer(6)]], device float2* part_ml [[buffer(7)]],
    \\    const device int* rpos [[buffer(8)]], const device int* rseg [[buffer(9)]],
    \\    constant Ink2SmallAttnArgs& a [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    \\    uint lane [[thread_index_in_simdgroup]]) {
    \\  const uint rgrp = tg.x, ng = a.heads / 2u, row = rgrp / ng, grp = rgrp % ng, kvh = grp / 3u;
    \\  const Ink2SmallSeg s = segs[rseg[row]];
    \\  const uint pos = uint(rpos[row]);
    \\  const uint lo = a.window && pos + 1u > a.window ? pos + 1u - a.window : 0u;
    \\  const uint first = a.window ? lo / a.chunk : a.c0;
    \\  const uint c = first + tg.y;
    \\  if (c > pos / a.chunk || (a.window && c < lo / a.chunk)) return;
    \\  const uint from = max(lo, c * a.chunk), to = min(pos + 1u, (c + 1u) * a.chunk);
    \\  const ulong head = ulong(s.off) + ulong(kvh) * a.ring * 128u;
    \\  const ulong prow0 = ulong(row) * a.heads + ulong(grp) * 2u;
    \\  float4 qv[2];
    \\  float r_lane[2];
    \\  const bool has_rel = from < to && (pos - (to - 1u)) < 1024u;
    \\  TF_UNROLL for (uint g = 0u; g < 2u; ++g) {
    \\    qv[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * 128u + lane * 4u));
    \\    r_lane[g] = (has_rel && lane < 16u) ? float(rel[(prow0 + g) * 16u + lane]) : 0.0f;
    \\  }
    \\  float4 acc[2] = {float4(0), float4(0)};
    \\  float top[2] = {-INFINITY, -INFINITY}, total[2] = {0.0f, 0.0f};
    \\  constexpr float LOG2E = 1.4426950408889634f;
    \\  for (uint k0 = from; k0 < to; k0 += 32u) {
    \\    const uint tile_to = min(k0 + 32u, to);
    \\    const bool tile_bias = has_rel && (pos - (tile_to - 1u)) < 1024u;
    \\    float bias_lane[2] = {0.0f, 0.0f};
    \\    if (tile_bias) {
    \\      const uint kp_lane = k0 + lane;
    \\      const bool need_b = kp_lane < tile_to && (pos - kp_lane) < 1024u;
    \\      const uint d_safe = need_b ? (pos - kp_lane) : 0u;
    \\      float ab0 = 0.0f, ab1 = 0.0f;
    \\      for (uint j = 0u; j < 16u; ++j) {
    \\        const float pj = need_b ? float(proj[j * 1024u + d_safe]) : 0.0f;
    \\        ab0 += simd_shuffle(r_lane[0], ushort(j)) * pj;
    \\        ab1 += simd_shuffle(r_lane[1], ushort(j)) * pj;
    \\      }
    \\      bias_lane[0] = need_b ? float(bfloat(ab0)) : 0.0f;
    \\      bias_lane[1] = need_b ? float(bfloat(ab1)) : 0.0f;
    \\    }
    \\    for (uint kp = k0; kp < tile_to; ++kp) {
    \\      const ulong at = head + ulong(kp % a.ring) * 128u;
    \\      const float4 kv = float4(*(const device bfloat4*)(kc + at + lane * 4u));
    \\      const float4 vv = float4(*(const device bfloat4*)(vc + at + lane * 4u));
    \\      TF_UNROLL for (uint g = 0u; g < 2u; ++g) {
    \\        const float ds = simd_sum(dot(qv[g], kv));
    \\        const float bias = tile_bias ? simd_shuffle(bias_lane[g], ushort(kp - k0)) : 0.0f;
    \\        const float sc = (ds * a.scale + bias) * LOG2E;
    \\        const float next = max(top[g], sc), a0 = precise::exp2(top[g] - next), b0 = precise::exp2(sc - next);
    \\        const float p = float(bfloat(b0));
    \\        total[g] = total[g] * a0 + p;
    \\        acc[g] = acc[g] * a0 + p * vv;
    \\        top[g] = next;
    \\      }
    \\    }
    \\  }
    \\  TF_UNROLL for (uint g = 0u; g < 2u; ++g) {
    \\    const ulong slot = (prow0 + g) * a.chunks + tg.y;
    \\    if (lane == 0u) part_ml[slot] = float2(top[g], total[g]);
    \\    *(device float4*)(part_o + slot * 128u + lane * 4u) = acc[g];
    \\  }
    \\}
    \\
    \\// Fused static conv + tap staging (eliminates 2 copy_bf16 dispatches + 1 barrier per static conv).
    \\struct Ink2SmallConvFusedArgs { uint rows, channels; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_conv_static_fused(
    \\    const device bfloat* old [[buffer(0)]], const device bfloat* fresh [[buffer(1)]],
    \\    const device bfloat* weight [[buffer(2)]], device bfloat* out [[buffer(3)]],
    \\    device bfloat* staged [[buffer(4)]], constant Ink2SmallConvFusedArgs& a [[buffer(5)]],
    \\    uint2 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
    \\  const uint c = tg.x * 256u + t;
    \\  if (c >= a.channels) return;
    \\  const uint r0 = tg.y * 16u;
    \\  if (r0 >= a.rows) return;
    \\  const uint r1 = min(r0 + 16u, a.rows);
    \\  const ulong C = a.channels;
    \\  const float4 w = float4(*(const device bfloat4*)(weight + c * 4u));
    \\  const float inv_s5 = precise::sqrt(5.0f);
    \\  if (tg.y == 0u) { staged[c] = old[c]; staged[C + c] = old[C + c]; staged[2u * C + c] = old[2u * C + c]; }
    \\  float h0 = r0 < 3u ? float(old[ulong(r0) * C + c]) : float(fresh[ulong(r0 - 3u) * C + c]);
    \\  float h1 = r0 < 2u ? float(old[ulong(r0 + 1u) * C + c]) : float(fresh[ulong(r0 - 2u) * C + c]);
    \\  float h2 = r0 < 1u ? float(old[ulong(r0 + 2u) * C + c]) : float(fresh[ulong(r0 - 1u) * C + c]);
    \\  for (uint r = r0; r < r1; ++r) {
    \\    const bfloat fb = fresh[ulong(r) * C + c];
    \\    staged[ulong(3u + r) * C + c] = fb;
    \\    const float f = float(fb);
    \\    float sum = f + w.x * h0 + w.y * h1 + w.z * h2 + w.w * f;
    \\    out[ulong(r) * C + c] = bfloat(precise::divide(sum, inv_s5));
    \\    h0 = h1; h1 = h2; h2 = f;
    \\  }
    \\}
    \\
    \\// Group-hoisted NAX 16x32x16 Q4/64 GEMM for Small DSpark (8 SGs split K, 4x fewer scale/bias loads, 8/16-row TG).
    \\struct Ink2SmallQ4Args { uint rows, n, k, ldy; };
    \\template <uint MAX_R>
    \\inline void small_q4_gemm_core(
    \\    const device ushort* w, const device bfloat* scales, const device bfloat* biases,
    \\    const device bfloat* y, device bfloat* out, constant Ink2SmallQ4Args& a,
    \\    uint2 tg, uint sg, uint lane, threadgroup float* part) {
    \\  const uint r_base = MAX_R * tg.y, col0 = 32u * tg.x;
    \\  if (r_base >= a.rows || col0 >= a.n || a.k < 512u || (a.k & 511u) != 0u) return;
    \\  const uint g_steps = a.k >> 9u, hpr = a.k >> 2u, gpr = a.k >> 6u;
    \\  const short2 home = tfp::frag_home(ushort(lane));
    \\  const uint hx = uint(home.x), hy = uint(home.y), hx4 = hx >> 2u;
    \\  const bool lr0 = r_base + hy < a.rows, lr1 = (MAX_R > 8u) && (r_base + hy + 8u < a.rows);
    \\  const uint id0 = col0 + hy, id1 = id0 + 8u, id2 = id0 + 16u, id3 = id0 + 24u;
    \\  const bool ln0 = id0 < a.n, ln1 = id1 < a.n, ln2 = id2 < a.n, ln3 = id3 < a.n;
    \\  using namespace mpp::tensor_ops;
    \\  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
    \\                                             matmul2d_descriptor::mode::multiply_accumulate);
    \\  matmul2d<shape, execution_simdgroup> op;
    \\  auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\  auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
    \\                                                            metal::remove_addrspace_t<decltype(right)>, float>();
    \\  TF_UNROLL for (short e = 0; e < 16; ++e) acc[e] = 0.0f;
    \\  if (MAX_R <= 8u) { left[4] = half(0.0); left[5] = half(0.0); left[6] = half(0.0); left[7] = half(0.0); }
    \\  const device ushort* w0 = w + ulong(id0) * hpr, *w1 = w + ulong(id1) * hpr;
    \\  const device ushort* w2 = w + ulong(id2) * hpr, *w3 = w + ulong(id3) * hpr;
    \\  const device bfloat* yr0 = y + ulong(r_base + hy) * a.k, *yr1 = y + ulong(r_base + hy + 8u) * a.k;
    \\#define SMALL_Q4_ROW(U, SC, BI, OFF) \
    \\  { \
    \\    const half4 wv = fma((SC), half4((U) & 0xfu, ((U) >> 4u) & 0xfu, ((U) >> 8u) & 0xfu, (U) >> 12u), (BI)); \
    \\    right[(OFF)] = wv[0]; right[(OFF) + 1] = wv[1]; right[(OFF) + 2] = wv[2]; right[(OFF) + 3] = wv[3]; \
    \\  }
    \\  const uint hx_p = hx4 << 2u;
    \\  for (uint g = sg * g_steps; g < (sg + 1u) * g_steps; ++g) {
    \\    const uint go = (g << 4u) + hx_p;
    \\    const half s0 = ln0 ? half(scales[ulong(id0) * gpr + g]) : half(0.0), b0 = ln0 ? half(biases[ulong(id0) * gpr + g]) : half(0.0);
    \\    const half s1 = ln1 ? half(scales[ulong(id1) * gpr + g]) : half(0.0), b1 = ln1 ? half(biases[ulong(id1) * gpr + g]) : half(0.0);
    \\    const half s2 = ln2 ? half(scales[ulong(id2) * gpr + g]) : half(0.0), b2 = ln2 ? half(biases[ulong(id2) * gpr + g]) : half(0.0);
    \\    const half s3 = ln3 ? half(scales[ulong(id3) * gpr + g]) : half(0.0), b3 = ln3 ? half(biases[ulong(id3) * gpr + g]) : half(0.0);
    \\    const ushort4 u0 = ln0 ? *(const device ushort4*)(w0 + go) : ushort4(0u);
    \\    const ushort4 u1 = ln1 ? *(const device ushort4*)(w1 + go) : ushort4(0u);
    \\    const ushort4 u2 = ln2 ? *(const device ushort4*)(w2 + go) : ushort4(0u);
    \\    const ushort4 u3 = ln3 ? *(const device ushort4*)(w3 + go) : ushort4(0u);
    \\    TF_UNROLL for (uint sub = 0u; sub < 4u; ++sub) {
    \\      const uint ko = (g << 6u) + (sub << 4u) + hx;
    \\      SMALL_Q4_ROW(uint(u0[sub]), s0, b0, 0); SMALL_Q4_ROW(uint(u1[sub]), s1, b1, 4);
    \\      SMALL_Q4_ROW(uint(u2[sub]), s2, b2, 8); SMALL_Q4_ROW(uint(u3[sub]), s3, b3, 12);
    \\      const half4 x0 = lr0 ? half4(float4(*(const device bfloat4*)(yr0 + ko))) : half4(half(0.0));
    \\      left[0] = x0[0]; left[1] = x0[1]; left[2] = x0[2]; left[3] = x0[3];
    \\      if (MAX_R > 8u) {
    \\        const half4 x1 = lr1 ? half4(float4(*(const device bfloat4*)(yr1 + ko))) : half4(half(0.0));
    \\        left[4] = x1[0]; left[5] = x1[1]; left[6] = x1[2]; left[7] = x1[3];
    \\      }
    \\      op.run(left, right, acc);
    \\    }
    \\  }
    \\#undef SMALL_Q4_ROW
    \\  const uint p0 = (sg * MAX_R + hy) * 32u + hx;
    \\  TF_UNROLL for (short e = 0; e < 4; ++e) { part[p0 + uint(e)] = acc[e]; part[p0 + 16u + uint(e)] = acc[8 + e]; }
    \\  if (MAX_R > 8u) {
    \\    const uint p1 = p0 + 256u;
    \\    TF_UNROLL for (short e = 0; e < 4; ++e) { part[p1 + uint(e)] = acc[4 + e]; part[p1 + 16u + uint(e)] = acc[12 + e]; }
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  if (col0 + lane < a.n) {
    \\    for (uint rr = sg; rr < MAX_R; rr += 8u) if (r_base + rr < a.rows) {
    \\      float v = part[rr * 32u + lane];
    \\      TF_UNROLL for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_R + rr) * 32u + lane];
    \\      out[ulong(r_base + rr) * a.ldy + col0 + lane] = bfloat(v);
    \\    }
    \\  }
    \\}
    \\#define SMALL_Q4_K(NAME, MR, NP) \
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void NAME( \
    \\    const device ushort* w [[buffer(0)]], const device bfloat* scales [[buffer(1)]], \
    \\    const device bfloat* biases [[buffer(2)]], const device bfloat* y [[buffer(3)]], \
    \\    device bfloat* out [[buffer(4)]], constant Ink2SmallQ4Args& a [[buffer(5)]], \
    \\    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]], \
    \\    uint lane [[thread_index_in_simdgroup]]) { \
    \\  threadgroup float part[NP]; small_q4_gemm_core<MR>(w, scales, biases, y, out, a, tg, sg, lane, part); \
    \\}
    \\SMALL_Q4_K(tf_ink2_small_q4_gemm_8, 8u, 2048)
    \\SMALL_Q4_K(tf_ink2_small_q4_gemm_16, 16u, 4096)
    \\#undef SMALL_Q4_K
    \\
    \\// Fused mlp_partial + next-layer widen (eliminates 49 widen dispatches + 49 barriers).
    \\struct Ink2SmallMlpPWArgs { uint count; };
    \\[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ink2_small_mlp_partial_widen(
    \\    device float* partial [[buffer(0)]], const device bfloat* mlp_conv [[buffer(1)]],
    \\    device bfloat* p [[buffer(2)]], constant Ink2SmallMlpPWArgs& a [[buffer(3)]],
    \\    uint i [[thread_position_in_grid]]) {
    \\  if (i >= a.count) return;
    \\  const bfloat bf = bfloat(partial[i] + float(mlp_conv[i]));
    \\  p[i] = bf;
    \\  partial[i] = float(bf);
    \\}
    \\
;
