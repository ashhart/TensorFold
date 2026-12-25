// TF_DSV41_EXL3_ROUND: one row's sums of a 6 bpw mcg matrix from int64 products; after the wide kernel's source.
struct TfDsv41X3rRow { half x[8192]; uint a[2][256], b[2][256], f[256], bad[32], wide; };

// Whether a half is 128 or more, an Inf or a NaN.
inline uint tf_dsv41_x3r_past(ushort h) { return uint(((uint(h) >> 10) & 31u) >= 22u); }

// x * 2^24 of a half below 128.
inline int tf_dsv41_x3r_xint(uint h) {
  const uint e = (h >> 10) & 31u, m = h & 1023u;
  const uint xi = e ? ((m | 1024u) << (min(e, 21u) - 1u)) : m;
  return (h >> 15) ? -int(xi) : int(xi);
}

#define TF_DSV41_X3R_MAC(s, X, J) \
  s += long(X) * long(int(float(tf_exl3_value(tf_exl3_walk_state<6, J>(c0, c1), 1u)) * 8192.0f))

// A lane's two columns over its K slice, exact in int64: |x * 2^24| < 2^31, |w * 2^13| < 2^15, K <= 8192.
inline void tf_dsv41_x3r_row_loop(const threadgroup ushort* x, const device uchar* base_n, ulong ks,
                                  uint b0, uint b1, uint lane, thread long& s0, thread long& s1) {
  const TfRowWalk walk = tf_exl3_walk_init<12>(lane);
  const uint xoff = 2u * (lane & 3u);
  uint p0 = 0u, p1 = 0u, p2 = 0u;
  if (b0 < b1) tf_exl3_walk_load<false, true>(base_n + ulong(b0) * ks, walk, p0, p1, p2);
  for (uint bb = b0; bb < b1; ++bb) {
    const uint w0 = p0, w1 = p1, w2 = p2;
    if (bb + 1u < b1) tf_exl3_walk_load<false, true>(base_n + ulong(bb + 1u) * ks, walk, p0, p1, p2);
    const uint c0 = (w0 << walk.bit) | ((w1 >> walk.shift) & walk.mask);
    const uint c1 = (w1 << walk.bit) | ((w2 >> walk.shift) & walk.mask);
    const threadgroup ushort* xr = x + (bb << 4u) + xoff;
    const int x0 = tf_dsv41_x3r_xint(xr[0]), x1 = tf_dsv41_x3r_xint(xr[1]);
    const int x2 = tf_dsv41_x3r_xint(xr[8]), x3 = tf_dsv41_x3r_xint(xr[9]);
    TF_DSV41_X3R_MAC(s0, x0, 0); TF_DSV41_X3R_MAC(s1, x0, 4);
    TF_DSV41_X3R_MAC(s0, x1, 1); TF_DSV41_X3R_MAC(s1, x1, 5);
    TF_DSV41_X3R_MAC(s0, x2, 2); TF_DSV41_X3R_MAC(s1, x2, 6);
    TF_DSV41_X3R_MAC(s0, x3, 3); TF_DSV41_X3R_MAC(s1, x3, 7);
  }
}

// The same slice in the wide kernel's two limbs with its Inf and NaN bits: any half.
inline void tf_dsv41_x3r_row_wide(const threadgroup ushort* x, const device uchar* base_n, ulong ks,
                                  uint b0, uint b1, uint lane, thread long (&sh)[2], thread long (&sl)[2], thread uint (&fl)[2]) {
  const uint xoff = 2u * (lane & 3u);
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * ks);
    const threadgroup ushort* xr = x + (bb << 4u) + xoff;
    for (uint i = 0u; i < 8u; ++i) {
      const uint h = xr[(i & 1u) + 8u * ((i >> 1u) & 1u)], e = (h >> 10) & 31u, m = h & 1023u, c = i >> 2u;
      const ushort state = tf_exl3_walk_general_state(tile, 12u, lane * 8u + 4u * c + (i & 3u));
      const long n = long(int(float(tf_exl3_value(state, 1u)) * 8192.0f));
      if (e == 31u) {
        const bool neg = ((h >> 15) != 0u) != (n < 0);
        fl[c] |= (m != 0u || n == 0) ? 1u : (neg ? 4u : 2u);
        continue;
      }
      const long mag = e ? long(ulong(m | 1024u) << (e - 1u)) : long(m);
      const long X = (h >> 15) ? -mag : mag;
      sh[c] += (X >> 20) * n;
      sl[c] += (X & 0xFFFFFl) * n;
    }
  }
}

// The four lanes of a column summed into each of them.
inline long tf_dsv41_x3r_quad(long s) {
  uint2 o = simd_shuffle_xor(uint2(uint(ulong(s)), uint(ulong(s) >> 32)), ushort(1));
  s += long(ulong(o.x) | (ulong(o.y) << 32));
  o = simd_shuffle_xor(uint2(uint(ulong(s)), uint(ulong(s) >> 32)), ushort(2));
  return s + long(ulong(o.x) | (ulong(o.y) << 32));
}

inline uint tf_dsv41_x3r_quad_or(uint f) {
  f |= simd_shuffle_xor(f, ushort(1));
  return f | simd_shuffle_xor(f, ushort(2));
}

inline long tf_dsv41_x3r_long(uint lo, uint hi) { return long(ulong(lo) | (ulong(hi) << 32)); }

// 16 columns a threadgroup of W = a.expert_id <= 16 K slices; x is the raw bf16 row or, with a.repeat, rotated.
[[kernel, max_total_threads_per_threadgroup(512)]] void tf_dsv41_x3r_row(
    const device ushort* x [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    const device uchar* trellis [[buffer(2)]],
    device float* sums [[buffer(3)]],
    constant TfExl3Args& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  const uint W = a.expert_id, nb = tg.x * 16u;
  threadgroup TfDsv41X3rRow u;
  // bad: the row holds a half from 128, an Inf or a NaN
  uint bad = 0u;
  if (a.repeat != 0u) {
    for (uint blk = sg; blk < (a.k / 128u); blk += W)
      for (uint j = 0u; j < 4u; ++j) {
        const uint k = blk * 128u + lane + 32u * j;
        bad |= tf_dsv41_x3r_past(x[k]);
        u.x[k] = as_type<half>(x[k]);
      }
  } else {
    // the default lane's rotate_in statements
    for (uint blk = sg; blk < (a.k / 128u); blk += W) {
      const uint base = blk * 128u;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) { const uint k = base + lane + 32u * j;
        v[j] = as_type<float>(uint(x[k]) << 16) * tf_exl3_scale(su, k, a.su_signs); }
      tf_exl3_hadamard(v, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const half h = half(v[j] * 0.08838834764831845f);
        bad |= tf_dsv41_x3r_past(as_type<ushort>(h));
        u.x[base + lane + 32u * j] = h;
      }
    }
  }
  bad = simd_or(bad);
  if (lane == 0u) u.bad[sg] = bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    uint any = 0u;
    for (uint w = 0u; w < W; ++w) any |= u.bad[w];
    u.wide = any;
  }
  const uint blocks = a.k >> 4u, b0 = (blocks * sg) / W, b1 = (blocks * (sg + 1u)) / W;
  const device uchar* base_n = trellis + ulong(nb >> 4u) * a.tile_n_stride;
  const threadgroup ushort* xs = reinterpret_cast<const threadgroup ushort*>(u.x);
  const bool first = (lane & 3u) == 0u, last = sg == 0u && lane < 16u;
  const uint c = sg * 16u + (lane >> 2u);
  long s0 = 0, s1 = 0;
  tf_dsv41_x3r_row_loop(xs, base_n, a.tile_k_stride, b0, b1, lane, s0, s1);
  s0 = tf_dsv41_x3r_quad(s0); s1 = tf_dsv41_x3r_quad(s1);
  if (first) {
    u.a[0][c] = uint(ulong(s0)); u.a[1][c] = uint(ulong(s0) >> 32);
    u.a[0][c + 8u] = uint(ulong(s1)); u.a[1][c + 8u] = uint(ulong(s1) >> 32);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (u.wide == 0u) {
    if (!last) return;
    long v = 0;
    for (uint w = 0u; w < W; ++w) v += tf_dsv41_x3r_long(u.a[0][w * 16u + lane], u.a[1][w * 16u + lane]);
    sums[nb + lane] = tf_dsv41_x3r_finish(0, v, 0u);
    return;
  }
  // every threadgroup of the launch holds the same row, so all of them come here together
  long sh[2] = {0, 0}, sl[2] = {0, 0};
  uint fl[2] = {0u, 0u};
  tf_dsv41_x3r_row_wide(xs, base_n, a.tile_k_stride, b0, b1, lane, sh, sl, fl);
  for (uint i = 0u; i < 2u; ++i) {
    sh[i] = tf_dsv41_x3r_quad(sh[i]); sl[i] = tf_dsv41_x3r_quad(sl[i]); fl[i] = tf_dsv41_x3r_quad_or(fl[i]);
    if (!first) continue;
    u.a[0][c + 8u * i] = uint(ulong(sl[i])); u.a[1][c + 8u * i] = uint(ulong(sl[i]) >> 32);
    u.b[0][c + 8u * i] = uint(ulong(sh[i])); u.b[1][c + 8u * i] = uint(ulong(sh[i]) >> 32);
    u.f[c + 8u * i] = fl[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (!last) return;
  long Hs = 0, Ls = 0;
  uint f = 0u;
  for (uint w = 0u; w < W; ++w) {
    const uint at = w * 16u + lane;
    Ls += tf_dsv41_x3r_long(u.a[0][at], u.a[1][at]);
    Hs += tf_dsv41_x3r_long(u.b[0][at], u.b[1][at]);
    f |= u.f[at];
  }
  sums[nb + lane] = tf_dsv41_x3r_finish(Hs, Ls, f);
}
