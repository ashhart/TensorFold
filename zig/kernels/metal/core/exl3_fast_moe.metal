// Pure Metal 3.2 EXL3 routed MoE: 16-col direct and V4 indirect-bucketed W=8 MoE.

template <uint H, uint W, uint Book, bool Aligned4>
inline void tf_exl3_fast_routed_loop(const device half* x, const device uchar* base_n,
                                     ulong ks, uint k_dim, uint row, uint b0, uint b1,
                                     TfFastWalk walk, const device half* tab,
                                     uint lane, uint sg, threadgroup float* red_buf) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  const device uchar* ptr = base_n + ulong(b0) * ks;
  const device half* xptr = x + ulong(row) * k_dim + (b0 << 4u) + xoff;
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#define TF_R16_BLOCK { \
  tf_fast_load_words<Two, Aligned4>(ptr, walk, p0, p1, p2); \
  const half2 xa = *(const device half2*)xptr; \
  const half2 xb = *(const device half2*)(xptr + 8u); \
  ptr += ks; xptr += 16u; \
  uint c0, c1; tf_fast_funnel<H>(p0, p1, p2, walk, c0, c1); \
  tf_fast_accum_scalar8<H, Book>(c0, c1, xa, xb, tab, a); }
  uint bb = b0;
  for (; bb + 1u < b1; bb += 2u) { TF_R16_BLOCK TF_R16_BLOCK }
  if (bb < b1) { TF_R16_BLOCK }
#undef TF_R16_BLOCK
  float s0 = (a[0] + a[1]) + (a[2] + a[3]);
  float s1 = (a[4] + a[5]) + (a[6] + a[7]);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 16u + c] = s0;
    red_buf[sg * 16u + c + 8u] = s1;
  }
}

template <uint H, uint W>
inline void tf_exl3_fast_routed_step(const device half* x, const device uchar* trellis,
                                     ulong ks, ulong ns, uint codebook, const device half* tab,
                                     device float* sums, constant TfExl3FastArgs& a,
                                     uint row, uint nb, uint lane, uint sg, threadgroup float* red_buf) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((ks & 3u) == 0u) && ((ns & 3u) == 0u);
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * ns;
  if (codebook == 2u) {
    if (aligned4) tf_exl3_fast_routed_loop<H, W, 2u, true>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_routed_loop<H, W, 2u, false>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
  } else if (codebook == 1u) {
    if (aligned4) tf_exl3_fast_routed_loop<H, W, 1u, true>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_routed_loop<H, W, 1u, false>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
  } else {
    if (aligned4) tf_exl3_fast_routed_loop<H, W, 0u, true>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_routed_loop<H, W, 0u, false>(x, base_n, ks, a.k, row, b0, b1, walk, tab, lane, sg, red_buf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? (W - 1u) : W;
    for (uint w = 0; w < wlim; ++w) s += red_buf[w * 16u + lane];
    sums[ulong(row) * a.n + nb + lane] = s;
  }
}

template <uint H, uint Book, bool Aligned4>
inline void tf_exl3_fast_routed_loop32(const device half* x, const device uchar* base_n,
                                       ulong ks, ulong ns, uint k_dim, uint row, uint b0, uint b1,
                                       TfFastWalk walk, const device half* tab,
                                       uint lane, uint sg, threadgroup float* red_buf) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  const device uchar* ptr0 = base_n + ulong(b0) * ks;
  const device uchar* ptr1 = ptr0 + ns;
  const device half* xptr = x + ulong(row) * k_dim + (b0 << 4u) + xoff;
  uint p0[2], p1[2], p2[2];
  float a[2][8];
  TF_FAST_UNROLL for (uint t = 0u; t < 2u; ++t) TF_FAST_UNROLL for (uint j = 0u; j < 8u; ++j) a[t][j] = 0.0f;
#define TF_R32_BLOCK { \
  tf_fast_load_words<Two, Aligned4>(ptr0, walk, p0[0], p1[0], p2[0]); \
  tf_fast_load_words<Two, Aligned4>(ptr1, walk, p0[1], p1[1], p2[1]); \
  const half2 xa = *(const device half2*)xptr; \
  const half2 xb = *(const device half2*)(xptr + 8u); \
  ptr0 += ks; ptr1 += ks; xptr += 16u; \
  TF_FAST_UNROLL for (uint t = 0u; t < 2u; ++t) { uint c0, c1; tf_fast_funnel<H>(p0[t], p1[t], p2[t], walk, c0, c1); tf_fast_accum_scalar8<H, Book>(c0, c1, xa, xb, tab, a[t]); } }
  uint bb = b0;
  for (; bb + 1u < b1; bb += 2u) { TF_R32_BLOCK TF_R32_BLOCK }
  if (bb < b1) { TF_R32_BLOCK }
#undef TF_R32_BLOCK
  float s0[2], s1[2];
  TF_FAST_UNROLL for (uint t = 0u; t < 2u; ++t) {
    s0[t] = (a[t][0] + a[t][1]) + (a[t][2] + a[t][3]);
    s1[t] = (a[t][4] + a[t][5]) + (a[t][6] + a[t][7]);
    s0[t] += simd_shuffle_xor(s0[t], ushort(1)); s0[t] += simd_shuffle_xor(s0[t], ushort(2));
    s1[t] += simd_shuffle_xor(s1[t], ushort(1)); s1[t] += simd_shuffle_xor(s1[t], ushort(2));
  }
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 32u + c] = s0[0]; red_buf[sg * 32u + c + 8u] = s1[0];
    red_buf[sg * 32u + 16u + c] = s0[1]; red_buf[sg * 32u + 16u + c + 8u] = s1[1];
  }
}

template <uint W>
inline void tf_exl3_fast_routed_general(const device half* x, const device uchar* trellis,
                                        ulong ks, ulong ns, uint halves, uint codebook, const device half* tab,
                                        device float* sums, constant TfExl3FastArgs& a,
                                        uint row, uint nb, uint lane, uint sg, threadgroup float* red_buf) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const uint xoff = 2u * (lane & 3u);
  const uint p0 = lane * 8u;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(trellis + ulong(bb) * ks + ulong(nb >> 4u) * ns);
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
  float s0 = (a0 + a1) + (a2 + a3);
  float s1 = (a4 + a5) + (a6 + a7);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 16u + c] = s0;
    red_buf[sg * 16u + c + 8u] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? (W - 1u) : W;
    for (uint w = 0; w < wlim; ++w) s += red_buf[w * 16u + lane];
    sums[ulong(row) * a.n + nb + lane] = s;
  }
}

#define TF_FAST_BATCHED_KERNEL(NAME, R) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(const device half* x [[buffer(0)]], \
                 const device TfExl3FastExpert* descriptors [[buffer(1)]], \
                 device float* sums [[buffer(2)]], \
                 constant TfExl3FastArgs& a [[buffer(3)]], \
                 const device half* table [[buffer(4)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  constexpr uint W = 8u; \
  threadgroup float red_buf[(R) * W * 16u]; \
  const uint expert = tg.y; \
  const uint nb = tg.x * 16u; \
  if (expert >= a.experts) return; \
  const TfExl3FastExpert desc = descriptors[expert]; \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint total_r = a.rows / a.experts; \
  const uint r0 = tg.z * R; \
  if (r0 >= total_r) return; \
  const uint rc = min(uint(R), total_r - r0); \
  const uint row_step = a.expert_id; \
  const uint base_row = (row_step == 1u) ? (expert * total_r + r0) : (expert + r0 * row_step); \
  const device half* tab = table + ulong(desc.codebook) * 65536u; \
  if (desc.halves == 6u)  { tf_exl3_fast_batched_step<6, R, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, base_row, row_step, rc, nb, lane, sg, red_buf); return; } \
  if (desc.halves == 8u)  { tf_exl3_fast_batched_step<8, R, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, base_row, row_step, rc, nb, lane, sg, red_buf); return; } \
  if (desc.halves == 10u) { tf_exl3_fast_batched_step<10, R, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, base_row, row_step, rc, nb, lane, sg, red_buf); return; } \
  if (desc.halves == 12u) { tf_exl3_fast_batched_step<12, R, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, base_row, row_step, rc, nb, lane, sg, red_buf); return; } \
  if (desc.halves == 4u)  { tf_exl3_fast_batched_step<4, R, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, base_row, row_step, rc, nb, lane, sg, red_buf); return; } \
  for (uint r = 0u; r < rc; ++r) { \
    tf_exl3_fast_routed_general<W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, base_row + r * row_step, nb, lane, sg, red_buf); \
    if (r + 1u < rc) threadgroup_barrier(mem_flags::mem_threadgroup); \
  } \
}

TF_FAST_BATCHED_KERNEL(tf_exl3_fast_batched_r2, 2)
TF_FAST_BATCHED_KERNEL(tf_exl3_fast_batched_r4, 4)
TF_FAST_BATCHED_KERNEL(tf_exl3_fast_batched_r5, 5)
TF_FAST_BATCHED_KERNEL(tf_exl3_fast_batched_r6, 6)

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_routed_narrow(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device uint* routes [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 16u];
  const uint row = tg.y;
  const uint nb = tg.x * 16u;
  if (row >= a.rows) return;
  const uint expert = routes[row];
  if (expert >= a.experts) return;
  const TfExl3FastExpert desc = descriptors[expert];
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  if (desc.halves == 6u)  { tf_exl3_fast_routed_step<6, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  if (desc.halves == 8u)  { tf_exl3_fast_routed_step<8, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  if (desc.halves == 10u) { tf_exl3_fast_routed_step<10, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  if (desc.halves == 12u) { tf_exl3_fast_routed_step<12, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  if (desc.halves == 4u)  { tf_exl3_fast_routed_step<4, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  if (desc.halves == 5u)  { tf_exl3_fast_routed_step<5, W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf); return; }
  tf_exl3_fast_routed_general<W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf);
}

#define TF_R32_STEP(H) { \
  const uint blocks = a.k >> 4u; const uint b0 = (blocks * sg) / 8u, b1 = (blocks * (sg + 1u)) / 8u; \
  const bool aligned4 = ((ulong(desc.trellis) & 3u) == 0u) && ((desc.tile_k_stride & 3u) == 0u) && ((desc.tile_n_stride & 3u) == 0u); \
  const TfFastWalk walk = tf_fast_walk_init<H>(lane); \
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride; \
  if (desc.codebook == 2u) { \
    if (aligned4) tf_exl3_fast_routed_loop32<H, 2u, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
    else tf_exl3_fast_routed_loop32<H, 2u, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
  } else if (desc.codebook == 1u) { \
    if (aligned4) tf_exl3_fast_routed_loop32<H, 1u, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
    else tf_exl3_fast_routed_loop32<H, 1u, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
  } else { \
    if (aligned4) tf_exl3_fast_routed_loop32<H, 0u, true>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
    else tf_exl3_fast_routed_loop32<H, 0u, false>(x, base_n, desc.tile_k_stride, desc.tile_n_stride, a.k, row, b0, b1, walk, tab, lane, sg, red_buf); \
  } \
  threadgroup_barrier(mem_flags::mem_threadgroup); \
  if (sg == 0u && lane < 32u) { float s = 0.0f; const uint wlim = TF_FAST_CTL == 2 ? 7u : 8u; for (uint w = 0u; w < wlim; ++w) s += red_buf[w * 32u + lane]; sums[ulong(row) * a.n + nb + lane] = s; } }

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_routed_narrow32(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device uint* routes [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float red_buf[8u * 32u];
  const uint row = tg.y, nb = tg.x * 32u;
  if (row >= a.rows) return;
  const uint expert = routes[row];
  if (expert >= a.experts) return;
  const TfExl3FastExpert desc = descriptors[expert];
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  if (nb + 16u >= width) {
    tf_exl3_fast_routed_general<8>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf);
    return;
  }
  if (desc.halves == 6u)  { TF_R32_STEP(6) return; }
  if (desc.halves == 8u)  { TF_R32_STEP(8) return; }
  if (desc.halves == 10u) { TF_R32_STEP(10) return; }
  if (desc.halves == 12u) { TF_R32_STEP(12) return; }
  if (desc.halves == 4u)  { TF_R32_STEP(4) return; }
  if (desc.halves == 5u)  { TF_R32_STEP(5) return; }
  tf_exl3_fast_routed_general<8>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, row, nb, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_fast_routed_general<8>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, row, nb + 16u, lane, sg, red_buf);
}
#undef TF_R32_STEP

// V4 INDIRECT-BUCKETED 16-COL W=8 ROUTED MoE (256 thr, H=6 R1/R2..4 + H=5 + H=8 + H=4 + other).
struct TfMoeJob {
  uint expert;
  uint count;
  uint rows[4];
};

struct TfMoePlan {
  uint ind[6][4]; // 6 x MTLDispatchThreadgroupsIndirectArguments: 0:H6_R1, 1:H6_R2..4, 2:H5, 3:H8, 4:H4, 5:other
  uint off[6];
  uint pad[2];
  TfMoeJob jobs[768];
};

[[kernel, max_total_threads_per_threadgroup(32)]] void tf_exl3_fast_moe_plan(
    const device uint* routes [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    device TfMoePlan* plan [[buffer(2)]],
    constant TfExl3FastArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint ex_arr[768];
  threadgroup uchar cnt_arr[768];
  threadgroup ushort row_arr[768][4];
  threadgroup uchar bkt_arr[768];
  threadgroup ushort open_job[1024];
  threadgroup ushort bcnt[6];
  threadgroup ushort boff[6];
  for (uint k = tid; k < 1024u; k += 32u) open_job[k] = 0xFFFFu;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    uint nj = 0u;
    const uint n = min(a.rows, 768u);
    const bool hashed = a.experts <= 1024u;
    for (uint i = 0u; i < n; ++i) {
      const uint ex = routes[i];
      if (ex >= a.experts) continue;
      uint found = 0xFFFFu;
      if (hashed) {
        const uint j = open_job[ex];
        if (j != 0xFFFFu) found = j;
      } else {
        for (uint j = 0u; j < nj; ++j) {
          if (ex_arr[j] == ex && cnt_arr[j] < 4u) {
            found = j;
            break;
          }
        }
      }
      if (found == 0xFFFFu) {
        ex_arr[nj] = ex;
        cnt_arr[nj] = 1u;
        row_arr[nj][0] = ushort(i);
        if (hashed) open_job[ex] = ushort(nj);
        ++nj;
      } else {
        const uint c = cnt_arr[found];
        row_arr[found][c] = ushort(i);
        cnt_arr[found] = uchar(c + 1u);
        if (hashed and c + 1u == 4u) open_job[ex] = 0xFFFFu;
      }
    }
    for (uint b = 0u; b < 6u; ++b) bcnt[b] = 0u;
    for (uint j = 0u; j < nj; ++j) {
      const TfExl3FastExpert d = descriptors[ex_arr[j]];
      const bool width_ok = (a.splits != 128u) || (d.reserved == 0u) || ((d.reserved & 127u) == 0u);
      const bool fast_ok = width_ok && (d.codebook == 2u) && ((ulong(d.trellis) & 3u) == 0u) &&
                           ((d.tile_k_stride & 3u) == 0u) && ((d.tile_n_stride & 3u) == 0u);
      uint b = 5u;
      if (fast_ok && d.halves == 6u) b = (cnt_arr[j] == 1u) ? 0u : 1u;
      else if (fast_ok && d.halves == 5u) b = 2u;
      else if (fast_ok && d.halves == 8u) b = 3u;
      else if (fast_ok && d.halves == 4u) b = 4u;
      bkt_arr[j] = uchar(b);
      bcnt[b] += 1u;
    }
    uint acc = 0u;
    const uint gx = (a.splits == 128u) ? (a.n / 128u) : (a.n / 16u);
    for (uint b = 0u; b < 6u; ++b) {
      boff[b] = ushort(acc);
      plan->off[b] = acc;
      const uint c = bcnt[b];
      plan->ind[b][0] = c > 0u ? gx : 0u;
      plan->ind[b][1] = c;
      plan->ind[b][2] = c > 0u ? 1u : 0u;
      plan->ind[b][3] = 0u;
      acc += c;
    }
    uint cur[6] = { boff[0], boff[1], boff[2], boff[3], boff[4], boff[5] };
    for (uint j = 0u; j < nj; ++j) {
      const uint dst = cur[bkt_arr[j]]++;
      const uint c = cnt_arr[j];
      plan->jobs[dst].expert = ex_arr[j];
      plan->jobs[dst].count = c;
      TF_FAST_UNROLL
      for (uint r = 0u; r < 4u; ++r) plan->jobs[dst].rows[r] = (r < c) ? row_arr[j][r] : 0u;
    }
  }
}

template <uint H, uint W>
inline void tf_exl3_fast_moe16_r1(const device half* x, const device uchar* base_n,
                                  ulong ks, uint k_dim, uint row, uint b0, uint b1,
                                  TfFastWalk walk, uint lane, uint sg,
                                  threadgroup float* red_buf, device float* sums, uint n_dim, uint nb) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_fast_load_words<Two, true>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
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
  float s0 = (a0 + a1) + (a2 + a3);
  float s1 = (a4 + a5) + (a6 + a7);
  s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
  s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    red_buf[sg * 16u + c] = s0;
    red_buf[sg * 16u + c + 8u] = s1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? (W - 1u) : W;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[w * 16u + lane];
    sums[ulong(row) * n_dim + nb + lane] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
  }
}

template <uint H, uint R, uint W>
inline void tf_exl3_fast_moe16_multi(const device half* x, const device uchar* base_n,
                                     ulong ks, uint k_dim, const thread uint (&job_rows)[4], uint rc,
                                     uint b0, uint b1, TfFastWalk walk, uint lane, uint sg,
                                     threadgroup float* red_buf, device float* sums, uint n_dim, uint nb) {
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_fast_load_words<Two, true>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  // The one-row chains and fold for each row, so a row's bits never depend on its job's other rows.
  float acc[R][8];
  TF_FAST_UNROLL for (uint r = 0u; r < R; ++r) TF_FAST_UNROLL for (uint j = 0u; j < 8u; ++j) acc[r][j] = 0.0f;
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
  TF_FAST_UNROLL
  for (uint r = 0u; r < R; ++r) {
    if (r >= rc) break;
    float s0 = (acc[r][0] + acc[r][1]) + (acc[r][2] + acc[r][3]);
    float s1 = (acc[r][4] + acc[r][5]) + (acc[r][6] + acc[r][7]);
    s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(r * W + sg) * 16u + c] = s0;
      red_buf[(r * W + sg) * 16u + c + 8u] = s1;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rc && lane < 16u) {
    float s = 0.0f;
    const uint wlim = TF_FAST_CTL == 2 ? (W - 1u) : W;
    for (uint w = 0u; w < wlim; ++w) s += red_buf[(sg * W + w) * 16u + lane];
    sums[ulong(job_rows[sg]) * n_dim + nb + lane] = (TF_FAST_CTL == 3) ? float(half(s)) : s;
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_h6_r1(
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
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 16u];
  const TfMoeJob job = plan->jobs[plan->off[0] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 16u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const TfFastWalk walk = tf_fast_walk_init<6>(lane);
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride;
  tf_exl3_fast_moe16_r1<6, W>(x, base_n, desc.tile_k_stride, a.k, job.rows[0], b0, b1, walk, lane, sg, red_buf, sums, a.n, nb);
}

#define TF_FAST_MOE_BUCKET_KERNEL(NAME, H, BUCKET) \
[[kernel, max_total_threads_per_threadgroup(256)]] void NAME(const device half* x [[buffer(0)]], \
                 const device TfExl3FastExpert* descriptors [[buffer(1)]], \
                 const device TfMoePlan* plan [[buffer(2)]], \
                 device float* sums [[buffer(3)]], \
                 constant TfExl3FastArgs& a [[buffer(4)]], \
                 const device half* table [[buffer(5)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  (void)table; \
  constexpr uint W = 8u; \
  threadgroup float red_buf[4u * W * 16u]; \
  const TfMoeJob job = plan->jobs[plan->off[BUCKET] + tg.y]; \
  const TfExl3FastExpert desc = descriptors[job.expert]; \
  const uint nb = tg.x * 16u; \
  const uint width = desc.reserved != 0u ? desc.reserved : a.n; \
  if (nb >= width) return; \
  const uint blocks = a.k >> 4u; \
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W; \
  const TfFastWalk walk = tf_fast_walk_init<H>(lane); \
  const device uchar* base_n = desc.trellis + ulong(nb >> 4u) * desc.tile_n_stride; \
  uint jr[4] = { job.rows[0], job.rows[1], job.rows[2], job.rows[3] }; \
  if (job.count == 1u) { \
    tf_exl3_fast_moe16_r1<H, W>(x, base_n, desc.tile_k_stride, a.k, jr[0], b0, b1, walk, lane, sg, red_buf, sums, a.n, nb); \
  } else if (job.count == 2u) { \
    tf_exl3_fast_moe16_multi<H, 2, W>(x, base_n, desc.tile_k_stride, a.k, jr, 2u, b0, b1, walk, lane, sg, red_buf, sums, a.n, nb); \
  } else { \
    tf_exl3_fast_moe16_multi<H, 4, W>(x, base_n, desc.tile_k_stride, a.k, jr, job.count, b0, b1, walk, lane, sg, red_buf, sums, a.n, nb); \
  } \
}

TF_FAST_MOE_BUCKET_KERNEL(tf_exl3_fast_moe_h6_r4, 6, 1)
TF_FAST_MOE_BUCKET_KERNEL(tf_exl3_fast_moe_h5_r4, 5, 2)
TF_FAST_MOE_BUCKET_KERNEL(tf_exl3_fast_moe_h8_r4, 8, 3)

// H4 exact begin: retain the generic per-row FMA chains and fold.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_h4_r4(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoePlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 16u];
  const TfMoeJob job = plan->jobs[plan->off[4] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 16u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  for (uint r = 0u; r < job.count; ++r) {
    tf_exl3_fast_routed_general<W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, job.rows[r], nb, lane, sg, red_buf);
    if (r + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
// H4 exact end.

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_fast_moe_other(
    const device half* x [[buffer(0)]],
    const device TfExl3FastExpert* descriptors [[buffer(1)]],
    const device TfMoePlan* plan [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3FastArgs& a [[buffer(4)]],
    const device half* table [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  constexpr uint W = 8u;
  threadgroup float red_buf[W * 16u];
  const TfMoeJob job = plan->jobs[plan->off[5] + tg.y];
  const TfExl3FastExpert desc = descriptors[job.expert];
  const uint nb = tg.x * 16u;
  const uint width = desc.reserved != 0u ? desc.reserved : a.n;
  if (nb >= width) return;
  const device half* tab = table + ulong(desc.codebook) * 65536u;
  for (uint r = 0u; r < job.count; ++r) {
    tf_exl3_fast_routed_general<W>(x, desc.trellis, desc.tile_k_stride, desc.tile_n_stride, desc.halves, desc.codebook, tab, sums, a, job.rows[r], nb, lane, sg, red_buf);
    if (r + 1u < job.count) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
