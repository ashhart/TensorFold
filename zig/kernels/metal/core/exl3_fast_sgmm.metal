// Pure Metal 3.2 hardware <metal_simdgroup_matrix> 16x32, 32x64, and 64x64 double-buffered EXL3 GEMM.

template <uint H, bool Mul1>
inline void tf_sgmm_decode_tile_h(const device uchar* ptr, bool aligned4, const device half* tab, uint lane,
                                  threadgroup half* wx, uint ld, uint col_off) {
  constexpr bool Two = (H <= 8u);
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  uint w0, w1, w2;
  if (aligned4) tf_fast_load_words<Two, true>(ptr, walk, w0, w1, w2);
  else tf_fast_load_words<Two, false>(ptr, walk, w0, w1, w2);
  uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
  const uint r0 = 2u * (lane & 3u);
  const uint c = col_off + (lane >> 2u);
  wx[(r0 + 0u) * ld + c]      = tf_fast_decode<Mul1>(tf_fast_state_h<H, 0>(c0, c1), tab);
  wx[(r0 + 1u) * ld + c]      = tf_fast_decode<Mul1>(tf_fast_state_h<H, 1>(c0, c1), tab);
  wx[(r0 + 8u) * ld + c]      = tf_fast_decode<Mul1>(tf_fast_state_h<H, 2>(c0, c1), tab);
  wx[(r0 + 9u) * ld + c]      = tf_fast_decode<Mul1>(tf_fast_state_h<H, 3>(c0, c1), tab);
  wx[(r0 + 0u) * ld + c + 8u] = tf_fast_decode<Mul1>(tf_fast_state_h<H, 4>(c0, c1), tab);
  wx[(r0 + 1u) * ld + c + 8u] = tf_fast_decode<Mul1>(tf_fast_state_h<H, 5>(c0, c1), tab);
  wx[(r0 + 8u) * ld + c + 8u] = tf_fast_decode<Mul1>(tf_fast_state_h<H, 6>(c0, c1), tab);
  wx[(r0 + 9u) * ld + c + 8u] = tf_fast_decode<Mul1>(tf_fast_state_h<H, 7>(c0, c1), tab);
}

inline void tf_sgmm_decode_tile(const device uchar* trellis, ulong ks, ulong ns, uint halves, uint codebook,
                                bool aligned4, const device half* tab, uint kb_idx, uint nt, uint lane,
                                threadgroup half* wx, uint ld, uint col_off) {
  const device uchar* ptr = trellis + ulong(kb_idx) * ks + ulong(nt) * ns;
  if (codebook == 2u) {
    if (halves == 8u)  { tf_sgmm_decode_tile_h<8, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 6u)  { tf_sgmm_decode_tile_h<6, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 5u)  { tf_sgmm_decode_tile_h<5, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 10u) { tf_sgmm_decode_tile_h<10, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 12u) { tf_sgmm_decode_tile_h<12, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 4u)  { tf_sgmm_decode_tile_h<4, true>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
  } else {
    if (halves == 8u)  { tf_sgmm_decode_tile_h<8, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 6u)  { tf_sgmm_decode_tile_h<6, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 5u)  { tf_sgmm_decode_tile_h<5, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 10u) { tf_sgmm_decode_tile_h<10, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 12u) { tf_sgmm_decode_tile_h<12, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
    if (halves == 4u)  { tf_sgmm_decode_tile_h<4, false>(ptr, aligned4, tab, lane, wx, ld, col_off); return; }
  }
  const uint p0 = lane * 8u;
  const uint r0 = 2u * (lane & 3u);
  const uint c = col_off + (lane >> 2u);
  const device ushort* tile = reinterpret_cast<const device ushort*>(ptr);
  if (codebook == 2u) {
    wx[(r0 + 0u) * ld + c]      = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 0u));
    wx[(r0 + 1u) * ld + c]      = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 1u));
    wx[(r0 + 8u) * ld + c]      = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 2u));
    wx[(r0 + 9u) * ld + c]      = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 3u));
    wx[(r0 + 0u) * ld + c + 8u] = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 4u));
    wx[(r0 + 1u) * ld + c + 8u] = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 5u));
    wx[(r0 + 8u) * ld + c + 8u] = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 6u));
    wx[(r0 + 9u) * ld + c + 8u] = tf_fast_mul1(tf_fast_general_state(tile, halves, p0 + 7u));
  } else {
    wx[(r0 + 0u) * ld + c]      = tab[tf_fast_general_state(tile, halves, p0 + 0u)];
    wx[(r0 + 1u) * ld + c]      = tab[tf_fast_general_state(tile, halves, p0 + 1u)];
    wx[(r0 + 8u) * ld + c]      = tab[tf_fast_general_state(tile, halves, p0 + 2u)];
    wx[(r0 + 9u) * ld + c]      = tab[tf_fast_general_state(tile, halves, p0 + 3u)];
    wx[(r0 + 0u) * ld + c + 8u] = tab[tf_fast_general_state(tile, halves, p0 + 4u)];
    wx[(r0 + 1u) * ld + c + 8u] = tab[tf_fast_general_state(tile, halves, p0 + 5u)];
    wx[(r0 + 8u) * ld + c + 8u] = tab[tf_fast_general_state(tile, halves, p0 + 6u)];
    wx[(r0 + 9u) * ld + c + 8u] = tab[tf_fast_general_state(tile, halves, p0 + 7u)];
  }
}

template <uint BM>
inline void tf_exl3_sgmm_body(const device half* x, const device uchar* trellis,
                              device float* sums, constant TfExl3FastArgs& a,
                              const device uint* routes, const device TfExl3FastExpert* descriptors,
                              const device half* table, uint lane, uint sg, uint tid, uint3 tg,
                              threadgroup half* wx0, threadgroup half* wx1,
                              threadgroup half* ax0, threadgroup half* ax1,
                              threadgroup float* st_buf) {
  threadgroup half* wx[2] = { wx0, wx1 };
  threadgroup half* ax[2] = { ax0, ax1 };
  const uint rb = tg.y * BM;
  const uint nb = tg.x * 64u;
  if (rb >= a.rows || nb >= a.n) return;

  const device uchar* data = trellis;
  ulong ks = a.tile_k_stride;
  ulong ns = a.tile_n_stride;
  uint halves = a.halves;
  uint codebook = a.codebook;
  uint width = a.n;
  if (a.indexed == 2u) {
    const uint expert = routes[rb];
    if (expert >= a.experts) return;
    const TfExl3FastExpert desc = descriptors[expert];
    data = desc.trellis;
    ks = desc.tile_k_stride;
    ns = desc.tile_n_stride;
    halves = desc.halves;
    codebook = desc.codebook;
    width = desc.reserved != 0u ? desc.reserved : a.n;
    if (nb >= width) return;
  }
  const device half* tab = table + ulong(codebook) * 65536u;
  const uint rows_here = min(BM, a.rows - rb);
  const bool aligned4 = ((ulong(data) & 3u) == 0u) && ((ks & 3u) == 0u) && ((ns & 3u) == 0u);
  const uint wr = (sg >> 1u) * 16u;
  const uint wc = (sg & 1u) * 32u;
  const uint ax_r = tid >> 2u;
  const uint ax_c = (tid & 3u) * 4u;
  const bool ax_valid = (ax_r < rows_here) && (a.indexed != 2u || routes[rb + ax_r] < a.experts);

  simdgroup_float8x8 acc[2][4];
  TF_FAST_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    TF_FAST_UNROLL
    for (uint c = 0u; c < 4u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint nt0 = nb >> 4u;
  const uint blocks = a.k >> 4u;
  uint cur = 0u;

  if (blocks > 0u) {
    if (sg < 4u && (nt0 + sg) * 16u < width)
      tf_sgmm_decode_tile(data, ks, ns, halves, codebook, aligned4, tab, 0u, nt0 + sg, lane, wx[0], 64u, sg * 16u);
    *(threadgroup half4*)(ax[0] + ax_r * 16u + ax_c) =
        ax_valid ? *(const device half4*)(x + ulong(rb + ax_r) * a.k + ax_c) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint bb = 0u; bb < blocks; ++bb) {
    const uint nxt = cur ^ 1u;
    if (bb + 1u < blocks) {
      if (sg < 4u && (nt0 + sg) * 16u < width)
        tf_sgmm_decode_tile(data, ks, ns, halves, codebook, aligned4, tab, bb + 1u, nt0 + sg, lane, wx[nxt], 64u, sg * 16u);
      *(threadgroup half4*)(ax[nxt] + ax_r * 16u + ax_c) =
          ax_valid ? *(const device half4*)(x + ulong(rb + ax_r) * a.k + (bb + 1u) * 16u + ax_c) : half4(0.0h);
    }
    TF_FAST_UNROLL
    for (uint ks8 = 0u; ks8 < 16u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1;
      simdgroup_load(ma0, ax[cur] + (wr + 0u) * 16u + ks8, 16u);
      simdgroup_load(ma1, ax[cur] + (wr + 8u) * 16u + ks8, 16u);
      TF_FAST_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_half8x8 mb;
        simdgroup_load(mb, wx[cur] + ks8 * 64u + wc + c * 8u, 64u);
        simdgroup_multiply_accumulate(acc[0][c], ma0, mb, acc[0][c]);
        simdgroup_multiply_accumulate(acc[1][c], ma1, mb, acc[1][c]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cur = nxt;
  }

  if (rb + wr + 16u <= a.rows && nb + wc + 32u <= width && a.indexed != 2u) {
    TF_FAST_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      TF_FAST_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_store(acc[r][c], sums + ulong(rb + wr + r * 8u) * a.n + nb + wc + c * 8u, a.n);
      }
    }
  } else {
    threadgroup float* st = st_buf + sg * 256u;
    TF_FAST_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      TF_FAST_UNROLL
      for (uint c = 0u; c < 4u; ++c) {
        simdgroup_store(acc[r][c], st + c * 8u, 32u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      TF_FAST_UNROLL
      for (uint i = lane; i < 256u; i += 32u) {
        const uint rr = rb + wr + r * 8u + (i >> 5u);
        const uint cc = nb + wc + (i & 31u);
        if (rr < a.rows && cc < width && (a.indexed != 2u || routes[rr] < a.experts)) {
          sums[ulong(rr) * a.n + cc] = st[i];
        }
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}

union TfSgmmShared32 {
  struct { half wx0[16 * 64]; half wx1[16 * 64]; } w;
  float st[4 * 256];
};
union TfSgmmShared64 {
  struct { half wx0[16 * 64]; half wx1[16 * 64]; half ax0[64 * 16]; half ax1[64 * 16]; } w;
  float st[8 * 256];
};
union TfSgmmShared16 {
  struct { half wx0[16 * 32]; half wx1[16 * 32]; half ax0[16 * 16]; half ax1[16 * 16]; } w;
  float st[2 * 128];
};

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3_sgmm_prefill_32(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    const device uint* routes [[buffer(4)]],
    const device TfExl3FastExpert* descriptors [[buffer(5)]],
    const device half* table [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup TfSgmmShared32 smem;
  threadgroup half ax0[32 * 16], ax1[32 * 16];
  tf_exl3_sgmm_body<32>(x, trellis, sums, a, routes, descriptors, table, lane, sg, tid, tg,
                        smem.w.wx0, smem.w.wx1, ax0, ax1, smem.st);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_sgmm_prefill_64(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    const device uint* routes [[buffer(4)]],
    const device TfExl3FastExpert* descriptors [[buffer(5)]],
    const device half* table [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup TfSgmmShared64 smem;
  tf_exl3_sgmm_body<64>(x, trellis, sums, a, routes, descriptors, table, lane, sg, tid, tg,
                        smem.w.wx0, smem.w.wx1, smem.w.ax0, smem.w.ax1, smem.st);
}

[[kernel, max_total_threads_per_threadgroup(64)]] void tf_exl3_sgmm_prefill_16(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    const device uint* routes [[buffer(4)]],
    const device TfExl3FastExpert* descriptors [[buffer(5)]],
    const device half* table [[buffer(6)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tid [[thread_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  (void)routes; (void)descriptors;
  threadgroup TfSgmmShared16 smem;
  threadgroup half* wx[2] = { smem.w.wx0, smem.w.wx1 };
  threadgroup half* ax[2] = { smem.w.ax0, smem.w.ax1 };
  const uint rb = tg.y * 16u;
  const uint nb = tg.x * 32u;
  if (rb >= a.rows || nb >= a.n) return;

  const device half* tab = table + ulong(a.codebook) * 65536u;
  const uint rows_here = min(16u, a.rows - rb);
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const uint wc = sg * 16u;
  const uint ax_r = tid >> 2u;
  const uint ax_c = (tid & 3u) * 4u;
  const bool ax_valid = (ax_r < rows_here);

  simdgroup_float8x8 acc[2][2];
  TF_FAST_UNROLL
  for (uint r = 0u; r < 2u; ++r) {
    TF_FAST_UNROLL
    for (uint c = 0u; c < 2u; ++c) acc[r][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint nt0 = nb >> 4u;
  const uint blocks = a.k >> 4u;
  const uint split = tg.z;
  const uint b0 = (a.splits > 1u) ? (blocks * split) / a.splits : 0u;
  const uint b1 = (a.splits > 1u) ? (blocks * (split + 1u)) / a.splits : blocks;
  uint cur = 0u;

  if (b0 < b1) {
    if ((nt0 + sg) * 16u < a.n)
      tf_sgmm_decode_tile(trellis, a.tile_k_stride, a.tile_n_stride, a.halves, a.codebook, aligned4, tab, b0, nt0 + sg, lane, wx[0], 32u, sg * 16u);
    *(threadgroup half4*)(ax[0] + ax_r * 16u + ax_c) =
        ax_valid ? *(const device half4*)(x + ulong(rb + ax_r) * a.k + b0 * 16u + ax_c) : half4(0.0h);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint bb = b0; bb < b1; ++bb) {
    const uint nxt = cur ^ 1u;
    if (bb + 1u < b1) {
      if ((nt0 + sg) * 16u < a.n)
        tf_sgmm_decode_tile(trellis, a.tile_k_stride, a.tile_n_stride, a.halves, a.codebook, aligned4, tab, bb + 1u, nt0 + sg, lane, wx[nxt], 32u, sg * 16u);
      *(threadgroup half4*)(ax[nxt] + ax_r * 16u + ax_c) =
          ax_valid ? *(const device half4*)(x + ulong(rb + ax_r) * a.k + (bb + 1u) * 16u + ax_c) : half4(0.0h);
    }
    TF_FAST_UNROLL
    for (uint ks8 = 0u; ks8 < 16u; ks8 += 8u) {
      simdgroup_half8x8 ma0, ma1, mb0, mb1;
      simdgroup_load(ma0, ax[cur] + 0u * 16u + ks8, 16u);
      simdgroup_load(ma1, ax[cur] + 8u * 16u + ks8, 16u);
      simdgroup_load(mb0, wx[cur] + ks8 * 32u + wc + 0u, 32u);
      simdgroup_load(mb1, wx[cur] + ks8 * 32u + wc + 8u, 32u);
      simdgroup_multiply_accumulate(acc[0][0], ma0, mb0, acc[0][0]);
      simdgroup_multiply_accumulate(acc[0][1], ma0, mb1, acc[0][1]);
      simdgroup_multiply_accumulate(acc[1][0], ma1, mb0, acc[1][0]);
      simdgroup_multiply_accumulate(acc[1][1], ma1, mb1, acc[1][1]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    cur = nxt;
  }

  device float* out_base = sums + ((a.splits > 1u) ? ulong(split) * ulong(a.rows) * a.n : 0ul);
  if (rb + 16u <= a.rows && nb + wc + 16u <= a.n) {
    TF_FAST_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      TF_FAST_UNROLL
      for (uint c = 0u; c < 2u; ++c) {
        simdgroup_store(acc[r][c], out_base + ulong(rb + r * 8u) * a.n + nb + wc + c * 8u, a.n);
      }
    }
  } else {
    threadgroup float* st = smem.st + sg * 128u;
    TF_FAST_UNROLL
    for (uint r = 0u; r < 2u; ++r) {
      simdgroup_store(acc[r][0], st + 0u, 16u);
      simdgroup_store(acc[r][1], st + 8u, 16u);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      TF_FAST_UNROLL
      for (uint i = lane; i < 128u; i += 32u) {
        const uint rr = rb + r * 8u + (i >> 4u);
        const uint cc = nb + wc + (i & 15u);
        if (rr < a.rows && cc < a.n) out_base[ulong(rr) * a.n + cc] = st[i];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
}
