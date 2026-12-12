// 1-pass in-threadgroup Split-K (W = a.expert_id simdgroups, 16 cols/TG) with compensated Knuth TwoSum.
inline void tf_exl3_walk_tsum(thread float& hi, thread float& lo, float p) {
  const float s = hi + p;
  const float v = s - hi;
  lo += (hi - (s - v)) + (p - v);
  hi = s;
}

inline void tf_exl3_walk_merge(thread float& hi, thread float& lo, float b_hi, float b_lo) {
  const float s = hi + b_hi;
  const float v = s - hi;
  lo += (hi - (s - v)) + (b_hi - v) + b_lo;
  hi = s;
}

// Fused FP16 FMA with bit-exact half(1024 + byte_sum): identical to tf_exl3_value(..., 2) for all 65,536 states.
inline half tf_exl3_walk_mul1(ushort state) {
  const uint x = uint(state) * 0x83DCD12Du;
  const uint bs = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const half hs = as_type<half>(ushort((bs * 0x00010001u + 0x64000000u) >> 16u));
  return fma(hs, as_type<half>(ushort(0x1EEEu)), as_type<half>(ushort(0xC931u)));
}

template <bool Mul1>
inline float tf_exl3_walk_val(ushort state, uint codebook) {
  return Mul1 ? float(tf_exl3_walk_mul1(state)) : float(tf_exl3_value(state, codebook));
}

template <uint S, uint J>
inline ushort tf_exl3_walk_state(uint c0, uint c1) {
  constexpr uint bit = S * J;
  if (bit <= 16u) return ushort((c0 >> (16u - bit)) & 0xFFFFu);
  if (bit <= 31u) return ushort(((c0 << (bit - 16u)) | (c1 >> (48u - bit))) & 0xFFFFu);
  return ushort((c1 >> (48u - bit)) & 0xFFFFu);
}

struct TfRowWalk {
  uint w0, w1, w2, bit, shift, mask;
};

template <uint H>
inline TfRowWalk tf_exl3_walk_init(uint lane) {
  constexpr uint TW = 4u * H, ring = 128u * H;
  const uint end = ((lane * 8u + 1u) * H - (H & 1u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  TfRowWalk w;
  w.w0 = start >> 5u;
  w.bit = start & 31u;
  w.shift = (32u - w.bit) & 31u;
  w.mask = 0u - uint(w.bit != 0u);
  w.w1 = w.w0 + 1u; if (w.w1 >= TW) w.w1 -= TW;
  w.w2 = w.w0 + 2u; if (w.w2 >= TW) w.w2 -= TW;
  return w;
}

template <bool Two, bool Aligned4>
inline void tf_exl3_walk_load(const device uchar* ptr, TfRowWalk w,
                              thread uint& p0, thread uint& p1, thread uint& p2) {
  if (Aligned4) {
    const device uint* q = reinterpret_cast<const device uint*>(ptr);
    p0 = q[w.w0]; p1 = q[w.w1]; p2 = Two ? 0u : q[w.w2];
  } else {
    const device ushort* q = reinterpret_cast<const device ushort*>(ptr);
    p0 = uint(q[2u * w.w0]) | (uint(q[2u * w.w0 + 1u]) << 16u);
    p1 = uint(q[2u * w.w1]) | (uint(q[2u * w.w1 + 1u]) << 16u);
    p2 = Two ? 0u : (uint(q[2u * w.w2]) | (uint(q[2u * w.w2 + 1u]) << 16u));
  }
}

inline ushort tf_exl3_walk_general_state(const device ushort* tile, uint halves, uint p) {
  const uint ring = 128u * halves;
  const uint end = ((p + 1u) * halves - ((halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1u;
  uint start = end + ring - 16u;
  if (start >= ring) start -= ring;
  const uint wi = start >> 5u, off = start & 31u;
  const uint lo = uint(tile[2u * wi]) | (uint(tile[2u * wi + 1u]) << 16u);
  if (off <= 16u) return ushort(lo >> (16u - off));
  const uint next = wi + 1u == 4u * halves ? 0u : wi + 1u;
  const uint hi = uint(tile[2u * next]) | (uint(tile[2u * next + 1u]) << 16u);
  return ushort((lo << (off - 16u)) | (hi >> (48u - off)));
}

inline void tf_exl3_walk_store_sg(float hi0, float lo0, float hi1, float lo1,
                                  uint lane, uint sg, threadgroup float2* red_buf) {
  tf_exl3_walk_merge(hi0, lo0, simd_shuffle_xor(hi0, ushort(1)), simd_shuffle_xor(lo0, ushort(1)));
  tf_exl3_walk_merge(hi0, lo0, simd_shuffle_xor(hi0, ushort(2)), simd_shuffle_xor(lo0, ushort(2)));
  tf_exl3_walk_merge(hi1, lo1, simd_shuffle_xor(hi1, ushort(1)), simd_shuffle_xor(lo1, ushort(1)));
  tf_exl3_walk_merge(hi1, lo1, simd_shuffle_xor(hi1, ushort(2)), simd_shuffle_xor(lo1, ushort(2)));
  if ((lane & 3u) == 0u) {
    const uint c = lane >> 2u;
    const float n0 = hi0 + lo0, v0 = n0 - hi0;
    red_buf[sg * 16u + c] = float2(n0, (hi0 - (n0 - v0)) + (lo0 - v0));
    const float n1 = hi1 + lo1, v1 = n1 - hi1;
    red_buf[sg * 16u + c + 8u] = float2(n1, (hi1 - (n1 - v1)) + (lo1 - v1));
  }
}

template <uint H, bool Mul1, bool Aligned4>
inline void tf_exl3_walk_loop(const device half* x, const device uchar* base_n,
                              ulong ks, uint codebook, uint b0, uint b1,
                              TfRowWalk walk, uint lane, uint sg, threadgroup float2* red_buf) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  float hi0 = 0.0f, lo0 = 0.0f, hi1 = 0.0f, lo1 = 0.0f;
  for (uint bb = b0; bb < b1; ++bb) {
    const uint w0 = p0, w1 = p1, w2 = p2;
    if (bb + 1u < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
    const uint c0 = (H == 8u) ? ((w0 << 20u) | (w1 >> 12u)) : ((w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask));
    const uint c1 = (H == 8u) ? (w1 << 20u) : (Two ? (w1 << walk.bit) : ((w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask)));
    const device half* xr = x + (bb << 4u) + xoff;
    const half2 xa = *(const device half2*)xr;
    const half2 xb = *(const device half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    tf_exl3_walk_tsum(hi0, lo0, x0 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 0>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x0 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 4>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x1 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 1>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x1 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 5>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x2 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 2>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x2 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 6>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x3 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 3>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x3 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 7>(c0, c1), codebook));
  }
  tf_exl3_walk_store_sg(hi0, lo0, hi1, lo1, lane, sg, red_buf);
}

// The fixed-order merge of the W slices' partials into sums: the walk's only write of them.
inline void tf_exl3_walk_reduce(threadgroup float2* red_buf, device float* sums,
                                uint nb, uint lane, uint sg, uint W) {
  if (sg == 0u && lane < 16u) {
    float high = 0.0f, low = 0.0f;
    for (uint w = 0u; w < W; ++w) {
      const float2 p = red_buf[w * 16u + lane];
      const float next = high + p.x, part = next - high;
      low += (high - (next - part)) + (p.x - part) + p.y;
      high = next;
    }
    sums[nb + lane] = high + low;
  }
}

template <uint H>
inline void tf_exl3_walk_step(const device half* x, const device uchar* trellis,
                              device float* sums, constant TfExl3Args& a,
                              uint nb, uint lane, uint sg, threadgroup float2* red_buf, uint W) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const TfRowWalk walk = tf_exl3_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  if (a.codebook == 2u) {
    if (aligned4) tf_exl3_walk_loop<H, true, true>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, sg, red_buf);
    else tf_exl3_walk_loop<H, true, false>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, sg, red_buf);
  } else {
    if (aligned4) tf_exl3_walk_loop<H, false, true>(x, base_n, a.tile_k_stride, a.codebook, b0, b1, walk, lane, sg, red_buf);
    else tf_exl3_walk_loop<H, false, false>(x, base_n, a.tile_k_stride, a.codebook, b0, b1, walk, lane, sg, red_buf);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_walk_reduce(red_buf, sums, nb, lane, sg, W);
}

inline void tf_exl3_walk_general(const device half* x, const device uchar* trellis,
                                 device float* sums, constant TfExl3Args& a,
                                 uint nb, uint lane, uint sg, threadgroup float2* red_buf, uint W) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const uint xoff = 2u * (lane & 3u), p0 = lane * 8u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  float hi0 = 0.0f, lo0 = 0.0f, hi1 = 0.0f, lo1 = 0.0f;
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * a.tile_k_stride);
    const device half* xr = x + (bb << 4u) + xoff;
    const half2 xa = *(const device half2*)xr;
    const half2 xb = *(const device half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    if (a.codebook == 2u) {
      tf_exl3_walk_tsum(hi0, lo0, x0 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 0u))));
      tf_exl3_walk_tsum(hi1, lo1, x0 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 4u))));
      tf_exl3_walk_tsum(hi0, lo0, x1 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 1u))));
      tf_exl3_walk_tsum(hi1, lo1, x1 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 5u))));
      tf_exl3_walk_tsum(hi0, lo0, x2 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 2u))));
      tf_exl3_walk_tsum(hi1, lo1, x2 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 6u))));
      tf_exl3_walk_tsum(hi0, lo0, x3 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 3u))));
      tf_exl3_walk_tsum(hi1, lo1, x3 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 7u))));
    } else {
      tf_exl3_walk_tsum(hi0, lo0, x0 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 0u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x0 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 4u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x1 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 1u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x1 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 5u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x2 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 2u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x2 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 6u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x3 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 3u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x3 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 7u), a.codebook)));
    }
  }
  tf_exl3_walk_store_sg(hi0, lo0, hi1, lo1, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    float high = 0.0f, low = 0.0f;
    for (uint w = 0u; w < W; ++w) {
      const float2 p = red_buf[w * 16u + lane];
      const float next = high + p.x, part = next - high;
      low += (high - (next - part)) + (p.x - part) + p.y;
      high = next;
    }
    sums[nb + lane] = high + low;
  }
}

[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_matmul_row_walk(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3Args& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id;
  threadgroup float2 red_buf[32 * 16u];
  const uint nb = tg.x * 16u;
  if (a.halves == 10u) { tf_exl3_walk_step<10>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 8u)  { tf_exl3_walk_step<8>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 12u) { tf_exl3_walk_step<12>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 6u)  { tf_exl3_walk_step<6>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 4u)  { tf_exl3_walk_step<4>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  tf_exl3_walk_general(x, trellis, sums, a, nb, lane, sg, red_buf, W);
}

template <uint H>
inline void tf_exl3_walk_mul1_run(const device half* x, const device uchar* trellis,
                                  device float* sums, constant TfExl3Args& a,
                                  uint nb, uint lane, uint sg, threadgroup float2* red_buf, uint W) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const TfRowWalk walk = tf_exl3_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  tf_exl3_walk_loop<H, true, true>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, sg, red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane < 16u) {
    float high = 0.0f, low = 0.0f;
    for (uint w = 0u; w < W; ++w) {
      const float2 p = red_buf[w * 16u + lane];
      const float next = high + p.x, part = next - high;
      low += (high - (next - part)) + (p.x - part) + p.y;
      high = next;
    }
    sums[nb + lane] = high + low;
  }
}

// Lean mul1-only walk: caller guarantees codebook 2, halves in {4,6,8,10,12}, and 4-byte-aligned trellis/strides.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_matmul_row_walk_mul1(
    const device half* x [[buffer(0)]],
    const device uchar* trellis [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfExl3Args& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id;
  threadgroup float2 red_buf[32 * 16u];
  const uint nb = tg.x * 16u;
  if (a.halves == 8u)  { tf_exl3_walk_mul1_run<8>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 10u) { tf_exl3_walk_mul1_run<10>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 12u) { tf_exl3_walk_mul1_run<12>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 4u)  { tf_exl3_walk_mul1_run<4>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
  if (a.halves == 6u)  { tf_exl3_walk_mul1_run<6>(x, trellis, sums, a, nb, lane, sg, red_buf, W); return; }
}

// One unrouted row's rotated x staged in threadgroup memory; the walk's partials alias its first 4096 bytes.
union TfExl3RotStage {
  half x_rot[8192];
  float2 red_buf[32 * 16u];
};

// The row's x times su through the normalized Hadamard into x_rot, statement for statement tf_exl3_rotate_in's.
inline void tf_exl3_walk_rot_in(const device ushort* x, const device ushort* su, constant TfExl3Args& a,
                                uint lane, uint sg, uint W, threadgroup half* x_rot) {
  const device ushort* scales = su;
  const uint signs = a.su_signs;
  const uint source = 0u;
  for (uint blk = sg; blk < (a.k / 128u); blk += W) {
    const uint base = blk * 128u;
    float v[4];
    for (uint j = 0; j < 4; ++j) { const uint k = base + lane + 32 * j;
      v[j] = as_type<float>(uint(x[ulong(source) * a.x_stride + k]) << 16) * tf_exl3_scale(scales, k, signs); }
    tf_exl3_hadamard(v, lane);
    for (uint j = 0; j < 4; ++j) x_rot[base + lane + 32 * j] = half(v[j] * 0.08838834764831845f);
  }
}

// The K-slice walk over threadgroup halves: tf_exl3_walk_loop's adds, its final store left to the caller.
template <uint H, bool Mul1, bool Aligned4>
inline void tf_exl3_walk_rot_loop(const threadgroup half* x, const device uchar* base_n,
                                  ulong ks, uint codebook, uint b0, uint b1, TfRowWalk walk, uint lane,
                                  thread float& hi0, thread float& lo0, thread float& hi1, thread float& lo1) {
  constexpr uint S = H >> 1u;
  constexpr bool Two = (H <= 8u);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  hi0 = 0.0f; lo0 = 0.0f; hi1 = 0.0f; lo1 = 0.0f;
  for (uint bb = b0; bb < b1; ++bb) {
    const uint w0 = p0, w1 = p1, w2 = p2;
    if (bb + 1u < b1) tf_exl3_walk_load<Two, Aligned4>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
    const uint c0 = (H == 8u) ? ((w0 << 20u) | (w1 >> 12u)) : ((w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask));
    const uint c1 = (H == 8u) ? (w1 << 20u) : (Two ? (w1 << walk.bit) : ((w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask)));
    const threadgroup half* xr = x + (bb << 4u) + xoff;
    const half2 xa = *(const threadgroup half2*)xr;
    const half2 xb = *(const threadgroup half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    tf_exl3_walk_tsum(hi0, lo0, x0 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 0>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x0 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 4>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x1 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 1>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x1 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 5>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x2 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 2>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x2 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 6>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi0, lo0, x3 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 3>(c0, c1), codebook));
    tf_exl3_walk_tsum(hi1, lo1, x3 * tf_exl3_walk_val<Mul1>(tf_exl3_walk_state<S, 7>(c0, c1), codebook));
  }
}

// tf_exl3_walk_general's adds over threadgroup halves, its final store left to the caller.
inline void tf_exl3_walk_rot_general(const threadgroup half* x, const device uchar* trellis,
                                     constant TfExl3Args& a, uint nb, uint lane, uint sg, uint W,
                                     thread float& hi0, thread float& lo0, thread float& hi1, thread float& lo1) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const uint xoff = 2u * (lane & 3u), p0 = lane * 8u;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  hi0 = 0.0f; lo0 = 0.0f; hi1 = 0.0f; lo1 = 0.0f;
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * a.tile_k_stride);
    const threadgroup half* xr = x + (bb << 4u) + xoff;
    const half2 xa = *(const threadgroup half2*)xr;
    const half2 xb = *(const threadgroup half2*)(xr + 8u);
    const float x0 = float(xa.x), x1 = float(xa.y), x2 = float(xb.x), x3 = float(xb.y);
    if (a.codebook == 2u) {
      tf_exl3_walk_tsum(hi0, lo0, x0 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 0u))));
      tf_exl3_walk_tsum(hi1, lo1, x0 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 4u))));
      tf_exl3_walk_tsum(hi0, lo0, x1 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 1u))));
      tf_exl3_walk_tsum(hi1, lo1, x1 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 5u))));
      tf_exl3_walk_tsum(hi0, lo0, x2 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 2u))));
      tf_exl3_walk_tsum(hi1, lo1, x2 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 6u))));
      tf_exl3_walk_tsum(hi0, lo0, x3 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 3u))));
      tf_exl3_walk_tsum(hi1, lo1, x3 * float(tf_exl3_walk_mul1(tf_exl3_walk_general_state(tile, a.halves, p0 + 7u))));
    } else {
      tf_exl3_walk_tsum(hi0, lo0, x0 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 0u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x0 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 4u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x1 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 1u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x1 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 5u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x2 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 2u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x2 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 6u), a.codebook)));
      tf_exl3_walk_tsum(hi0, lo0, x3 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 3u), a.codebook)));
      tf_exl3_walk_tsum(hi1, lo1, x3 * float(tf_exl3_value(tf_exl3_walk_general_state(tile, a.halves, p0 + 7u), a.codebook)));
    }
  }
}

// tf_exl3_walk_step's slice choice over threadgroup halves.
template <uint H>
inline void tf_exl3_walk_rot_run(const threadgroup half* x, const device uchar* trellis, constant TfExl3Args& a,
                                 uint nb, uint lane, uint sg, uint W,
                                 thread float& hi0, thread float& lo0, thread float& hi1, thread float& lo1) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const bool aligned4 = ((ulong(trellis) & 3u) == 0u) && ((a.tile_k_stride & 3u) == 0u) && ((a.tile_n_stride & 3u) == 0u);
  const TfRowWalk walk = tf_exl3_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  if (a.codebook == 2u) {
    if (aligned4) tf_exl3_walk_rot_loop<H, true, true>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, hi0, lo0, hi1, lo1);
    else tf_exl3_walk_rot_loop<H, true, false>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, hi0, lo0, hi1, lo1);
  } else {
    if (aligned4) tf_exl3_walk_rot_loop<H, false, true>(x, base_n, a.tile_k_stride, a.codebook, b0, b1, walk, lane, hi0, lo0, hi1, lo1);
    else tf_exl3_walk_rot_loop<H, false, false>(x, base_n, a.tile_k_stride, a.codebook, b0, b1, walk, lane, hi0, lo0, hi1, lo1);
  }
}

// tf_exl3_walk_mul1_run's slice choice over threadgroup halves: codebook 2, halves in {4,6,8,10,12}, 4-byte aligned.
template <uint H>
inline void tf_exl3_walk_rot_mul1_run(const threadgroup half* x, const device uchar* trellis, constant TfExl3Args& a,
                                      uint nb, uint lane, uint sg, uint W,
                                      thread float& hi0, thread float& lo0, thread float& hi1, thread float& lo1) {
  const uint blocks = a.k >> 4u;
  const uint b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const TfRowWalk walk = tf_exl3_walk_init<H>(lane);
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  tf_exl3_walk_rot_loop<H, true, true>(x, base_n, a.tile_k_stride, 2u, b0, b1, walk, lane, hi0, lo0, hi1, lo1);
}

// Fused rotate_in + walk of one unrouted row: x is raw bf16 and the rotated row never leaves threadgroup memory.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_matmul_row_walk_rot(
    const device ushort* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    const device uchar* trellis [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3Args& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id;
  threadgroup TfExl3RotStage u;
  const uint nb = tg.x * 16u;
  tf_exl3_walk_rot_in(x, su, a, lane, sg, W, u.x_rot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float hi0 = 0.0f, lo0 = 0.0f, hi1 = 0.0f, lo1 = 0.0f;
  if (a.halves == 10u) tf_exl3_walk_rot_run<10>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 8u) tf_exl3_walk_rot_run<8>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 12u) tf_exl3_walk_rot_run<12>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 6u) tf_exl3_walk_rot_run<6>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 4u) tf_exl3_walk_rot_run<4>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else tf_exl3_walk_rot_general(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_walk_store_sg(hi0, lo0, hi1, lo1, lane, sg, u.red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_walk_reduce(u.red_buf, sums, nb, lane, sg, W);
}

// Lean fused walk: caller guarantees codebook 2, halves in {4,6,8,10,12}, and 4-byte-aligned trellis/strides.
[[kernel, max_total_threads_per_threadgroup(1024)]] void tf_exl3_matmul_row_walk_rot_mul1(
    const device ushort* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    const device uchar* trellis [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3Args& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id;
  threadgroup TfExl3RotStage u;
  const uint nb = tg.x * 16u;
  tf_exl3_walk_rot_in(x, su, a, lane, sg, W, u.x_rot);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float hi0 = 0.0f, lo0 = 0.0f, hi1 = 0.0f, lo1 = 0.0f;
  if (a.halves == 8u) tf_exl3_walk_rot_mul1_run<8>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 10u) tf_exl3_walk_rot_mul1_run<10>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 12u) tf_exl3_walk_rot_mul1_run<12>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 4u) tf_exl3_walk_rot_mul1_run<4>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  else if (a.halves == 6u) tf_exl3_walk_rot_mul1_run<6>(u.x_rot, trellis, a, nb, lane, sg, W, hi0, lo0, hi1, lo1);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_walk_store_sg(hi0, lo0, hi1, lo1, lane, sg, u.red_buf);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  tf_exl3_walk_reduce(u.red_buf, sums, nb, lane, sg, W);
}
