// Pure Metal 3.2 EXL3 fast dense (128-col fused, 16-col narrow, and 16-col batched-matrix multi-row) kernels.

// 1. FUSED 128-COLUMN DENSE DECODE (KW=2 x 8 N-tiles = 16 warps = 512 threads, fused fwht128 + sv + bias).
template <uint H, uint R, uint KW, bool Mul1, bool Aligned4>
inline void tf_exl3_fast_dense_loop(const device half* x, const device uchar* base_n,
                                    ulong ks, uint k_dim, uint rows_total, uint row0,
                                    uint b0, uint b1, TfFastWalk walk, const device half* tab,
                                    uint lane, uint n_sg, uint k_sg, threadgroup float* red_buf) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);

  if (R == 1u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const device half* xr = x + ulong(row0) * k_dim + (bb << 4u) + xoff;
      const half2 xa = *(const device half2*)xr;
      const half2 xb = *(const device half2*)(xr + 8u);
      a0 = tf_fast_fma_step(float(xa.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 0>(c0, c1), tab)), a0);
      a1 = tf_fast_fma_step(float(xa.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 1>(c0, c1), tab)), a1);
      a2 = tf_fast_fma_step(float(xb.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 2>(c0, c1), tab)), a2);
      a3 = tf_fast_fma_step(float(xb.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 3>(c0, c1), tab)), a3);
      a4 = tf_fast_fma_step(float(xa.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 4>(c0, c1), tab)), a4);
      a5 = tf_fast_fma_step(float(xa.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 5>(c0, c1), tab)), a5);
      a6 = tf_fast_fma_step(float(xb.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 6>(c0, c1), tab)), a6);
      a7 = tf_fast_fma_step(float(xb.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 7>(c0, c1), tab)), a7);
    }
    float s0 = (a0 + a1) + (a2 + a3);
    float s1 = (a4 + a5) + (a6 + a7);
    s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
    s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) == 0u) {
      const uint c = n_sg * 16u + (lane >> 2u);
      red_buf[k_sg * 128u + c] = s0;
      red_buf[k_sg * 128u + c + 8u] = s1;
    }
  } else {
    float acc0[R], acc1[R];
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const uint kb = bb << 4u;
      half2 xa[R], xb[R];
      TF_FAST_UNROLL
      for (uint r = 0; r < R; ++r) {
        if (row0 + r < rows_total) {
          const device half* xr = x + ulong(row0 + r) * k_dim + kb + xoff;
          xa[r] = *(const device half2*)xr;
          xb[r] = *(const device half2*)(xr + 8u);
        } else {
          xa[r] = half2(0.0h);
          xb[r] = half2(0.0h);
        }
      }
      tf_fast_accum_multi<S, R, Mul1>(c0, c1, tab, xa, xb, acc0, acc1);
    }
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) {
      if (row0 + r >= rows_total) break;
      float s0 = acc0[r]; s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
      float s1 = acc1[r]; s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
      if ((lane & 3u) == 0u) {
        const uint c = n_sg * 16u + (lane >> 2u);
        red_buf[(r * KW + k_sg) * 128u + c] = s0;
        red_buf[(r * KW + k_sg) * 128u + c + 8u] = s1;
      }
    }
  }
}

template <uint H, uint R, uint KW>
inline void tf_exl3_fast_dense_body(const device half* x, const device uchar* trellis,
                                    const device ushort* sv, const device half* bias,
                                    device uchar* y, constant TfExl3FastArgs& a,
                                    const device uint* output_ids, const device half* table,
                                    uint lane, uint sg, uint3 tg, threadgroup float* red_buf) {
  const uint row0 = tg.y * R;
  const uint nb = tg.x * 128u;
  if (row0 >= a.rows || nb >= a.n) return;
  const uint n_sg = sg & 7u, k_sg = sg >> 3u;
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * k_sg) / KW, b1 = (blocks * (k_sg + 1u)) / KW;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  const device half* tab = table + ulong(a.codebook) * 65536u;
  const device uchar* base_n = trellis + ulong((nb >> 4u) + n_sg) * a.tile_n_stride;

  if (a.codebook == 2u) {
    if (aligned4) tf_exl3_fast_dense_loop<H, R, KW, true, true>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, n_sg, k_sg, red_buf);
    else tf_exl3_fast_dense_loop<H, R, KW, true, false>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, n_sg, k_sg, red_buf);
  } else {
    if (aligned4) tf_exl3_fast_dense_loop<H, R, KW, false, true>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, n_sg, k_sg, red_buf);
    else tf_exl3_fast_dense_loop<H, R, KW, false, false>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, n_sg, k_sg, red_buf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < R) {
    const uint row = row0 + sg;
    if (row < a.rows) {
      float v[4];
      TF_FAST_UNROLL
      for (uint j = 0; j < 4u; ++j) {
        float s = 0.0f;
        TF_FAST_UNROLL
        for (uint kw = 0; kw < KW; ++kw) s += red_buf[(sg * KW + kw) * 128u + lane + 32u * j];
        v[j] = s;
      }
      tf_fast_hadamard(v, lane);
      const uint dest = a.output_ids ? output_ids[row] : row;
      TF_FAST_UNROLL
      for (uint j = 0; j < 4u; ++j) {
        const uint n = nb + lane + 32u * j;
        float out = (v[j] * 0.08838834764831845f) * tf_fast_scale(sv, n, a.sv_signs);
        if (a.has_bias) out += float(bias[n]);
        const ulong at = ulong(dest) * a.y_stride + n;
        if (a.output_f32) reinterpret_cast<device float*>(y)[at] = out;
        else reinterpret_cast<device bfloat*>(y)[at] = bfloat(out);
      }
    }
  }
}

#define TF_FAST_DENSE_KERNEL(NAME, H, R, KW) \
[[kernel, max_total_threads_per_threadgroup(512)]] void NAME(const device half* x [[buffer(0)]], \
                 const device uchar* trellis [[buffer(1)]], \
                 const device ushort* sv [[buffer(2)]], \
                 const device half* bias [[buffer(3)]], \
                 device uchar* y [[buffer(4)]], \
                 constant TfExl3FastArgs& a [[buffer(5)]], \
                 const device uint* output_ids [[buffer(6)]], \
                 const device half* table [[buffer(7)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float red_buf[(R) * (KW) * 128u]; \
  tf_exl3_fast_dense_body<H, R, KW>(x, trellis, sv, bias, y, a, output_ids, table, lane, sg, tg, red_buf); \
}

TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h6_r1,  6, 1, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h6_r2,  6, 2, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h6_r4,  6, 4, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h6_r5,  6, 5, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h6_r6,  6, 6, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h8_r1,  8, 1, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h8_r2,  8, 2, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h8_r4,  8, 4, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h8_r5,  8, 5, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h8_r6,  8, 6, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h10_r1, 10, 1, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h10_r2, 10, 2, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h10_r4, 10, 4, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h10_r5, 10, 5, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h10_r6, 10, 6, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h12_r1, 12, 1, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h12_r2, 12, 2, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h12_r4, 12, 4, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h12_r5, 12, 5, 2)
TF_FAST_DENSE_KERNEL(tf_exl3_fast_dense_h12_r6, 12, 6, 2)

// 2. NARROW-MATRIX 16-COLUMN DECODE (16 warps for R<=2, 8 warps for R>=4).
template <uint H, uint R, uint W, bool Mul1, bool Aligned4>
inline void tf_exl3_fast_narrow_loop(const device half* x, const device uchar* base_n,
                                     ulong ks, uint k_dim, uint rows_total, uint row0,
                                     uint b0, uint b1, TfFastWalk walk, const device half* tab,
                                     uint lane, uint sg, threadgroup float* red_buf) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);

  if (R == 1u) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const device half* xr = x + ulong(row0) * k_dim + (bb << 4u) + xoff;
      const half2 xa = *(const device half2*)xr;
      const half2 xb = *(const device half2*)(xr + 8u);
      a0 = tf_fast_fma_step(float(xa.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 0>(c0, c1), tab)), a0);
      a1 = tf_fast_fma_step(float(xa.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 1>(c0, c1), tab)), a1);
      a2 = tf_fast_fma_step(float(xb.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 2>(c0, c1), tab)), a2);
      a3 = tf_fast_fma_step(float(xb.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 3>(c0, c1), tab)), a3);
      a4 = tf_fast_fma_step(float(xa.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 4>(c0, c1), tab)), a4);
      a5 = tf_fast_fma_step(float(xa.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 5>(c0, c1), tab)), a5);
      a6 = tf_fast_fma_step(float(xb.x), float(tf_fast_decode<Mul1>(tf_fast_state<S, 6>(c0, c1), tab)), a6);
      a7 = tf_fast_fma_step(float(xb.y), float(tf_fast_decode<Mul1>(tf_fast_state<S, 7>(c0, c1), tab)), a7);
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
  } else {
    float acc0[R], acc1[R];
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
    for (uint bb = b0; bb < b1; ++bb) {
      const uint w0 = p0, w1 = p1, w2 = p2;
      if (bb + 1u < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
      uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
      const uint kb = bb << 4u;
      half2 xa[R], xb[R];
      TF_FAST_UNROLL
      for (uint r = 0; r < R; ++r) {
        if (row0 + r < rows_total) {
          const device half* xr = x + ulong(row0 + r) * k_dim + kb + xoff;
          xa[r] = *(const device half2*)xr;
          xb[r] = *(const device half2*)(xr + 8u);
        } else {
          xa[r] = half2(0.0h);
          xb[r] = half2(0.0h);
        }
      }
      tf_fast_accum_multi<S, R, Mul1>(c0, c1, tab, xa, xb, acc0, acc1);
    }
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) {
      if (row0 + r >= rows_total) break;
      float s0 = acc0[r]; s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
      float s1 = acc1[r]; s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
      if ((lane & 3u) == 0u) {
        const uint c = lane >> 2u;
        red_buf[(r * W + sg) * 16u + c] = s0;
        red_buf[(r * W + sg) * 16u + c + 8u] = s1;
      }
    }
  }
}

template <uint H, uint R, uint W>
inline void tf_exl3_fast_narrow_body(const device half* x, const device uchar* trellis,
                                     device float* sums, constant TfExl3FastArgs& a,
                                     const device half* table, uint lane, uint sg, uint3 tg,
                                     threadgroup float* red_buf) {
  const uint row0 = tg.y * R;
  const uint nb = tg.x * 16u;
  if (row0 >= a.rows || nb >= a.n) return;
  const uint blocks = a.k >> 4u;
  const uint split = tg.z;
  const uint sb0 = (a.splits > 1u) ? (blocks * split) / a.splits : 0u;
  const uint sb1 = (a.splits > 1u) ? (blocks * (split + 1u)) / a.splits : blocks;
  const uint sblocks = sb1 - sb0;
  const uint b0 = sb0 + (sblocks * sg) / W, b1 = sb0 + (sblocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  const device half* tab = table + ulong(a.codebook) * 65536u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;

  if (a.codebook == 2u) {
    if (aligned4) tf_exl3_fast_narrow_loop<H, R, W, true, true>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_narrow_loop<H, R, W, true, false>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, sg, red_buf);
  } else {
    if (aligned4) tf_exl3_fast_narrow_loop<H, R, W, false, true>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_narrow_loop<H, R, W, false, false>(x, base_n, a.tile_k_stride, a.k, a.rows, row0, b0, b1, walk, tab, lane, sg, red_buf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16u) {
    const ulong split_base = (a.splits > 1u) ? ulong(split) * ulong(a.rows) * a.n : 0ul;
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) {
      const uint row = row0 + r;
      if (row >= a.rows) break;
      float s = 0.0f;
      TF_FAST_UNROLL
      for (uint w = 0; w < W; ++w) s += red_buf[(r * W + w) * 16u + lane];
      sums[split_base + ulong(row) * a.n + nb + lane] = s;
    }
  }
}

#define TF_FAST_NARROW_KERNEL(NAME, H, R, W) \
[[kernel, max_total_threads_per_threadgroup((W) * 32)]] void NAME(const device half* x [[buffer(0)]], \
                 const device uchar* trellis [[buffer(1)]], \
                 device float* sums [[buffer(2)]], \
                 constant TfExl3FastArgs& a [[buffer(3)]], \
                 const device half* table [[buffer(4)]], \
                 uint lane [[thread_index_in_simdgroup]], \
                 uint sg [[simdgroup_index_in_threadgroup]], \
                 uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float red_buf[(R) * (W) * 16u]; \
  tf_exl3_fast_narrow_body<H, R, W>(x, trellis, sums, a, table, lane, sg, tg, red_buf); \
}

TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h6_r1,  6, 1, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h6_r2,  6, 2, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h6_r4,  6, 4,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h6_r5,  6, 5,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h6_r6,  6, 6,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h8_r1,  8, 1, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h8_r2,  8, 2, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h8_r4,  8, 4,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h8_r5,  8, 5,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h8_r6,  8, 6,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h10_r1, 10, 1, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h10_r2, 10, 2, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h10_r4, 10, 4,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h10_r5, 10, 5,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h10_r6, 10, 6,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h12_r1, 12, 1, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h12_r2, 12, 2, 16)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h12_r4, 12, 4,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h12_r5, 12, 5,  8)
TF_FAST_NARROW_KERNEL(tf_exl3_fast_narrow_h12_r6, 12, 6,  8)

// 3. 16-COLUMN MULTI-ROW BATCHED-MATRIX DECODE (8 warps = 256 threads).
template <uint H, uint R, uint W, bool Mul1, bool Aligned4>
inline void tf_exl3_fast_batched_loop(const device half* x, const device uchar* base_n,
                                      ulong ks, uint k_dim, uint base_row, uint row_step, uint row_count,
                                      uint b0, uint b1, TfFastWalk walk, const device half* tab,
                                      uint lane, uint sg, threadgroup float* red_buf) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  float acc0[R], acc1[R];
  TF_FAST_UNROLL
  for (uint r = 0; r < R; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  for (uint bb = b0; bb < b1; ++bb) {
    const uint w0 = p0, w1 = p1, w2 = p2;
    if (bb + 1u < b1) tf_fast_load_words<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
    uint c0, c1; tf_fast_funnel<H>(w0, w1, w2, walk, c0, c1);
    const uint kb = bb << 4u;
    half2 xa[R], xb[R];
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) {
      if (r < row_count) {
        const uint row = base_row + r * row_step;
        const device half* xr = x + ulong(row) * k_dim + kb + xoff;
        xa[r] = *(const device half2*)xr;
        xb[r] = *(const device half2*)(xr + 8u);
      } else {
        xa[r] = half2(0.0h);
        xb[r] = half2(0.0h);
      }
    }
    tf_fast_accum_multi<S, R, Mul1>(c0, c1, tab, xa, xb, acc0, acc1);
  }
  TF_FAST_UNROLL
  for (uint r = 0; r < R; ++r) {
    if (r >= row_count) break;
    float s0 = acc0[r]; s0 += simd_shuffle_xor(s0, ushort(1)); s0 += simd_shuffle_xor(s0, ushort(2));
    float s1 = acc1[r]; s1 += simd_shuffle_xor(s1, ushort(1)); s1 += simd_shuffle_xor(s1, ushort(2));
    if ((lane & 3u) == 0u) {
      const uint c = lane >> 2u;
      red_buf[(r * W + sg) * 16u + c] = s0;
      red_buf[(r * W + sg) * 16u + c + 8u] = s1;
    }
  }
}

template <uint H, uint R, uint W>
inline void tf_exl3_fast_batched_step(const device half* x, const device uchar* trellis,
                                      ulong ks, ulong ns, uint codebook, const device half* tab,
                                      device float* sums, constant TfExl3FastArgs& a,
                                      uint base_row, uint row_step, uint row_count, uint nb,
                                      uint lane, uint sg, threadgroup float* red_buf) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((ks & 3u) == 0u) && ((ns & 3u) == 0u);
  const TfFastWalk walk = tf_fast_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * ns;
  if (codebook == 2u) {
    if (aligned4) tf_exl3_fast_batched_loop<H, R, W, true, true>(x, base_n, ks, a.k, base_row, row_step, row_count, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_batched_loop<H, R, W, true, false>(x, base_n, ks, a.k, base_row, row_step, row_count, b0, b1, walk, tab, lane, sg, red_buf);
  } else {
    if (aligned4) tf_exl3_fast_batched_loop<H, R, W, false, true>(x, base_n, ks, a.k, base_row, row_step, row_count, b0, b1, walk, tab, lane, sg, red_buf);
    else tf_exl3_fast_batched_loop<H, R, W, false, false>(x, base_n, ks, a.k, base_row, row_step, row_count, b0, b1, walk, tab, lane, sg, red_buf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < 16u) {
    TF_FAST_UNROLL
    for (uint r = 0; r < R; ++r) {
      if (r >= row_count) break;
      const uint row = base_row + r * row_step;
      float s = 0.0f;
      TF_FAST_UNROLL
      for (uint w = 0; w < W; ++w) s += red_buf[(r * W + w) * 16u + lane];
      sums[ulong(row) * a.n + nb + lane] = s;
    }
  }
}
