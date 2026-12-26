// V5 128-col coalesced routed MoE (16 warps = 512 thr = 8 N-tiles x KW=2: exact 128B cache-line bursts).

template <uint H, uint KW>
inline void tf_exl3_fast_moe128_r1(const device half* x, const device uchar* base_n,
                                   ulong ks, uint k_dim, uint row, uint b0, uint b1,
                                   TfFastWalk walk, uint lane, uint n_sg, uint k_sg, uint sg,
                                   threadgroup float* red_buf, device float* sums, uint n_dim, uint nb, uint width) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  const bool col_active = (nb + n_sg * 16u) < width;
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (col_active && b0 < b1) tf_fast_load_words<Two, true>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (col_active) {
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, true>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const device half* xr = x + ulong(row) * k_dim + (bb << 4u) + xoff;
      const half2 xa = *(const device half2*)xr;
      const half2 xb = *(const device half2*)(xr + 8u);
      a0 = tf_fast_fma_step(float(xa.x), float(tf_fast_mul1(tf_fast_state_h<H, 0>(c0, c1))), a0);
      a1 = tf_fast_fma_step(float(xa.y), float(tf_fast_mul1(tf_fast_state_h<H, 1>(c0, c1))), a1);
      a2 = tf_fast_fma_step(float(xb.x), float(tf_fast_mul1(tf_fast_state_h<H, 2>(c0, c1))), a2);
      a3 = tf_fast_fma_step(float(xb.y), float(tf_fast_mul1(tf_fast_state_h<H, 3>(c0, c1))), a3);
      a4 = tf_fast_fma_step(float(xa.x), float(tf_fast_mul1(tf_fast_state_h<H, 4>(c0, c1))), a4);
      a5 = tf_fast_fma_step(float(xa.y), float(tf_fast_mul1(tf_fast_state_h<H, 5>(c0, c1))), a5);
      a6 = tf_fast_fma_step(float(xb.x), float(tf_fast_mul1(tf_fast_state_h<H, 6>(c0, c1))), a6);
      a7 = tf_fast_fma_step(float(xb.y), float(tf_fast_mul1(tf_fast_state_h<H, 7>(c0, c1))), a7);
    }
  }
  float s0 = (a0 + a1) + (a2 + a3);
  float s1 = (a4 + a5) + (a6 + a7);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[k_sg * 128u + n_sg * 16u + c] = s0;
    red_buf[k_sg * 128u + n_sg * 16u + c + 8u] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint kw_lim = TF_FAST_CTL == 2 ? (KW - 1u) : KW;
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = lane + 32u * j;
      if (nb + idx < width) {
        float s = 0.0f;
        TF_FAST_UNROLL
        for (uint kw = 0u; kw < kw_lim; ++kw) s += red_buf[kw * 128u + idx];
        sums[ulong(row) * n_dim + nb + idx] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
      }
    }
  }
}

template <uint H, uint R, uint KW>
inline void tf_exl3_fast_moe128_multi(const device half* x, const device uchar* base_n,
                                      ulong ks, uint k_dim, const thread uint (&job_rows)[4], uint rc,
                                      uint b0, uint b1, TfFastWalk walk, uint lane, uint n_sg, uint k_sg, uint sg,
                                      threadgroup float* red_buf, device float* sums, uint n_dim, uint nb, uint width) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  const bool col_active = (nb + n_sg * 16u) < width;
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (col_active && b0 < b1) tf_fast_load_words<Two, true>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  // The one-row chains and fold for each row, so a row's bits never depend on its job's other rows.
  float acc[R][8];
  TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) TF_FAST_UNROLL for (uint j = 0u; j < 8u; ++j) acc[r][j] = 0.0f;
  if (col_active) {
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, true>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const uint kb = bb << 4u;
      half2 xa[R], xb[R];
      TF_FAST_UNROLL
      for (uint r = 0u; r < R; ++r) {
        if (r < rc) {
          const device half* xr = x + ulong(job_rows[r]) * k_dim + kb + xoff;
          xa[r] = *(const device half2*)xr;
          xb[r] = *(const device half2*)(xr + 8u);
        } else {
          xa[r] = half2(0.0h);
          xb[r] = half2(0.0h);
        }
      }
      tf_fast_accum_scalar8_multi<H, R>(c0, c1, xa, xb, acc);
    }
  }
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    if (r >= rc) break;
    float s0 = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
    float s1 = (acc[r][4] + acc[r][5]) + (acc[r][6] + acc[r][7]);
    s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(r * KW + k_sg) * 128u + n_sg * 16u + c] = s0;
      red_buf[(r * KW + k_sg) * 128u + n_sg * 16u + c + 8u] = s1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rc) {
    const uint kw_lim = TF_FAST_CTL == 2 ? (KW - 1u) : KW;
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = lane + 32u * j;
      if (nb + idx < width) {
        float s = 0.0f;
        TF_FAST_UNROLL
        for (uint kw = 0u; kw < kw_lim; ++kw) s += red_buf[(sg * KW + kw) * 128u + idx];
        sums[ulong(job_rows[sg]) * n_dim + nb + idx] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
      }
    }
  }
}

template <uint KW>
inline void tf_exl3_fast_moe128_general_r1(const device half* x, const device uchar* trellis,
                                           ulong ks, ulong ns, uint halves, uint codebook, const device half* tab,
                                           device float* sums, constant TfExl3FastArgs& a,
                                           uint row, uint nb, uint width, uint lane, uint n_sg, uint k_sg, uint sg,
                                           threadgroup float* red_buf) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * k_sg) / KW, b1 = (blocks * (k_sg + 1u)) / KW;
  const uint col = nb + n_sg * 16u;
  const uint xoff = 2u * (lane & 3u);
  const uint p0 = lane * 8u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  if (col < width) {
    for (uint bb = b0; bb < b1; ++bb) {
      const device ushort* tile = reinterpret_cast<const device ushort*>(trellis + ulong(bb) * ks + ulong(col >> 4u) * ns);
      const device half* xr = x + ulong(row) * a.k + (bb << 4u) + xoff;
      const half2 xa = *(const device half2*)xr;
      const half2 xb = *(const device half2*)(xr + 8u);
      if (codebook == 2u) {
        a0 = tf_fast_fma_step(float(xa.x), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 0u))), a0);
        a1 = tf_fast_fma_step(float(xa.y), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 1u))), a1);
        a2 = tf_fast_fma_step(float(xb.x), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 2u))), a2);
        a3 = tf_fast_fma_step(float(xb.y), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 3u))), a3);
        a4 = tf_fast_fma_step(float(xa.x), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 4u))), a4);
        a5 = tf_fast_fma_step(float(xa.y), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 5u))), a5);
        a6 = tf_fast_fma_step(float(xb.x), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 6u))), a6);
        a7 = tf_fast_fma_step(float(xb.y), float(tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 7u))), a7);
      } else if (codebook == 1u) {
        a0 = tf_fast_fma_step(float(xa.x), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 0u))), a0);
        a1 = tf_fast_fma_step(float(xa.y), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 1u))), a1);
        a2 = tf_fast_fma_step(float(xb.x), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 2u))), a2);
        a3 = tf_fast_fma_step(float(xb.y), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 3u))), a3);
        a4 = tf_fast_fma_step(float(xa.x), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 4u))), a4);
        a5 = tf_fast_fma_step(float(xa.y), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 5u))), a5);
        a6 = tf_fast_fma_step(float(xb.x), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 6u))), a6);
        a7 = tf_fast_fma_step(float(xb.y), float(tf_fast_mcg(tf_fast_general_state(tile, halves, p0 + 7u))), a7);
      } else {
        a0 = tf_fast_fma_step(float(xa.x), float(tab[tf_fast_general_state(tile, halves, p0 + 0u)]), a0);
        a1 = tf_fast_fma_step(float(xa.y), float(tab[tf_fast_general_state(tile, halves, p0 + 1u)]), a1);
        a2 = tf_fast_fma_step(float(xb.x), float(tab[tf_fast_general_state(tile, halves, p0 + 2u)]), a2);
        a3 = tf_fast_fma_step(float(xb.y), float(tab[tf_fast_general_state(tile, halves, p0 + 3u)]), a3);
        a4 = tf_fast_fma_step(float(xa.x), float(tab[tf_fast_general_state(tile, halves, p0 + 4u)]), a4);
        a5 = tf_fast_fma_step(float(xa.y), float(tab[tf_fast_general_state(tile, halves, p0 + 5u)]), a5);
        a6 = tf_fast_fma_step(float(xb.x), float(tab[tf_fast_general_state(tile, halves, p0 + 6u)]), a6);
        a7 = tf_fast_fma_step(float(xb.y), float(tab[tf_fast_general_state(tile, halves, p0 + 7u)]), a7);
      }
    }
  }
  float s0 = (a0 + a1) + (a2 + a3);
  float s1 = (a4 + a5) + (a6 + a7);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[k_sg * 128u + n_sg * 16u + c] = s0;
    red_buf[k_sg * 128u + n_sg * 16u + c + 8u] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    const uint kw_lim = TF_FAST_CTL == 2 ? (KW - 1u) : KW;
    TF_FAST_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint idx = lane + 32u * j;
      if (nb + idx < width) {
        float s = 0.0f;
        TF_FAST_UNROLL
        for (uint kw = 0u; kw < kw_lim; ++kw) s += red_buf[kw * 128u + idx];
        sums[ulong(row) * a.n + nb + idx] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_fast_moe128_h6_r1(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoePlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)table;
  constexpr uint KW = 2u;
  threadgroup float red_buf[KW * 128u];
  const TfMoeJob job = plan->jobs[plan->off[0] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 128u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint n_sg = sg & 7u, k_sg = sg >> 3u;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * k_sg) / KW, b1 = (blocks * (k_sg + 1u)) / KW;
  const TfFastWalk walk = tf_fast_walk_init<6>(lane);
  const device uchar* base_n = desc.trellis + ulong((nb >> 4u) + n_sg) * desc.tile_n_stride;
  tf_exl3_fast_moe128_r1<6, KW>(x, base_n, desc.tile_k_stride, a.k, job.rows[0], b0, b1, walk, lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width);
}

#define TF_FAST_MOE128_BUCKET_KERNEL(NAME, H, BUCKET) \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(const device half* x [[buffer(0)]], \
                 const device TfExl3FastExpert* descriptors [[buffer(1)]], \
                 const device TfMoePlan* plan [[buffer(2)]], \
                 device float* sums [[buffer(3)]], \
                 constant TfExl3FastArgs& a [[buffer(4)]], \
                 const device half* table [[buffer(5)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  (void)table; \
  constexpr uint KW = 2u; \
  threadgroup float red_buf[4u * KW * 128u]; \
  const TfMoeJob job = plan->jobs[plan->off[BUCKET] + tg.y]; \
  const TfExl3FastExpert desc = descriptors[job.expert]; \
  const uint nb = tg.x * 128u; \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint n_sg = sg & 7u, k_sg = sg >> 3u; \
  const uint blocks = a.k >> 4u; \
  const uint b0 = (blocks * k_sg) / KW, b1 = (blocks * (k_sg + 1u)) / KW; \
  const TfFastWalk walk = tf_fast_walk_init<H>(lane); \
  const device uchar* base_n = desc.trellis + ulong((nb >> 4u) + n_sg) * desc.tile_n_stride; \
  uint jr[4] = { job.rows[0], job.rows[1], job.rows[2], job.rows[3] }; \
  if (job.count == 1u) { \
    tf_exl3_fast_moe128_r1<H, KW>(x, base_n, desc.tile_k_stride, a.k, jr[0], b0, b1, walk, lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width); \
  } else if (job.count == 2u) { \
    tf_exl3_fast_moe128_multi<H, 2, KW>(x, base_n, desc.tile_k_stride, a.k, jr, 2u, b0, b1, walk, lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width); \
  } else { \
    tf_exl3_fast_moe128_multi<H, 4, KW>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, b0, b1, walk, lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width); \
  } \
}

TF_FAST_MOE128_BUCKET_KERNEL(tf_exl3_fast_moe128_h6_r4, 6, 1)
TF_FAST_MOE128_BUCKET_KERNEL(tf_exl3_fast_moe128_h5_r4, 5, 2)
TF_FAST_MOE128_BUCKET_KERNEL(tf_exl3_fast_moe128_h8_r4, 8, 3)

// H4 exact begin: retain the generic per-row FMA chains and fold.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_fast_moe128_h4_r4(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoePlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint KW = 2u;
  threadgroup float red_buf[KW * 128u];
  const TfMoeJob job = plan->jobs[plan->off[4] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 128u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint n_sg = sg & 7u, k_sg = sg >> 3u;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  for (uint r = 0u; r < job.count; ++r) {
    tf_exl3_fast_moe128_general_r1<KW>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, job.rows[r], nb, width, lane, n_sg, k_sg, sg, red_buf);
    if (r + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// H4 exact end.

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_fast_moe128_other(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoePlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint KW = 2u;
  threadgroup float red_buf[KW * 128u];
  const TfMoeJob job = plan->jobs[plan->off[5] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 128u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint n_sg = sg & 7u, k_sg = sg >> 3u;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  for (uint r = 0u; r < job.count; ++r) {
    tf_exl3_fast_moe128_general_r1<KW>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, job.rows[r], nb, width, lane, n_sg, k_sg, sg, red_buf);
    if (r + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void tf_exl3_fast_moe128_direct(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device uint* routes [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint KW = 2u;
  threadgroup float red_buf[KW * 128u];
  const uint row = tg.y;
  const uint nb = tg.x * 128u;
  if (row >= a.rows) return;
  const uint expert = routes[row];
  if (expert >= a.experts) return;
  const TfExl3FastExpert desc = descriptors[expert];
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint n_sg = sg & 7u, k_sg = sg >> 3u;
  const bool fast_ok = (desc.codebook == 2u) && ((ulong(desc.trellis) & 3u) == 0u) &&
                       ((desc.tile_k_stride & 3u) == 0u) && ((desc.tile_n_stride & 3u) == 0u) &&
                       (nb + 128u <= width);
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * k_sg) / KW, b1 = (blocks * (k_sg + 1u)) / KW;
  const device uchar* base_n = desc.trellis + ulong((nb >> 4u) + n_sg) * desc.tile_n_stride;
  if (fast_ok && desc.halves == 6u) {
    tf_exl3_fast_moe128_r1<6, KW>(x, base_n, desc.tile_k_stride, a.k, row, b0, b1, tf_fast_walk_init<6>(lane), lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width);
    return;
  }
  if (fast_ok && desc.halves == 8u) {
    tf_exl3_fast_moe128_r1<8, KW>(x, base_n, desc.tile_k_stride, a.k, row, b0, b1, tf_fast_walk_init<8>(lane), lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width);
    return;
  }
  if (fast_ok && desc.halves == 5u) {
    tf_exl3_fast_moe128_r1<5, KW>(x, base_n, desc.tile_k_stride, a.k, row, b0, b1, tf_fast_walk_init<5>(lane), lane, n_sg, k_sg, sg, red_buf, sums, a.n, nb, width);
    return;
  }
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  tf_exl3_fast_moe128_general_r1<KW>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, row, nb, width, lane, n_sg, k_sg, sg, red_buf);
}
