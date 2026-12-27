// Dense 6-bit TFQ6 products of a window, on `ling_window_eight` of tfq6_window.metal; the shared kernels' bits.

/// Tfq6Params of tfq6/tfq6.metal.
struct LingWindowDense {
  uint rows, n, k, orig_n, orig_k, ldx, ldo, rate_x2, has_su, has_sv, is_mixed, add_res, n_experts, row_off, k_off, pad0;
};

// Eight products in FP32, one after the other.
inline float ling_window_dot(LingWindowEight w, float4 x0, float4 x1, float sum) {
  sum = fma(float(w.a.x), x0.x, sum);
  sum = fma(float(w.a.y), x0.y, sum);
  sum = fma(float(w.a.z), x0.z, sum);
  sum = fma(float(w.a.w), x0.w, sum);
  sum = fma(float(w.b.x), x1.x, sum);
  sum = fma(float(w.b.y), x1.y, sum);
  sum = fma(float(w.b.z), x1.z, sum);
  return fma(float(w.b.w), x1.w, sum);
}

// ROWS rows of 128 outputs; each simdgroup takes two 16-row tiles, so a loaded input serves both.
template <uint ROWS>
inline void ling_window_rows(const device uint* W, const device half* sc, const device float* X, uint k, ushort sg,
                             ushort lane, threadgroup float* sums) {
  constexpr uint TILES = 2u;
  const LingWindowLane c = ling_window_lane<12u>(lane);
  const float unit = TFQ6_UNIT_TBL[12];
  const device float* x = X + (lane & 1u) * 8u;
  float acc[TILES][ROWS];
  TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) acc[t][m] = 0.0f;
  for (uint bc = 0u; bc < (k >> 7); ++bc) {
    float b[TILES][ROWS];
    TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) b[t][m] = 0.0f;
    TF_UNROLL2 for (uint tc = 0u; tc < 8u; ++tc) {
      LingWindowEight w[TILES];
      TF_UNROLL for (uint t = 0u; t < TILES; ++t)
        w[t] = ling_window_eight<12u>(W, (bc * 64u + tc * 8u + sg * TILES + t) * 48u, c);
      TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
        const device float4* v = reinterpret_cast<const device float4*>(x + (m * k + bc * 128u + tc * 16u));
        const float4 x0 = v[0], x1 = v[1];
        TF_UNROLL for (uint t = 0u; t < TILES; ++t) b[t][m] = ling_window_dot(w[t], x0, x1, b[t][m]);
      }
    }
    const float scale = float(sc[bc]) * unit;
    TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) acc[t][m] = fma(b[t][m], scale, acc[t][m]);
  }
  TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
    const float v = acc[t][m] + simd_shuffle_xor(acc[t][m], 1);
    if ((lane & 1u) == 0u) sums[m * 128u + (sg * TILES + t) * 16u + (lane >> 1)] = v;
  }
}

// 128 outputs a threadgroup, up to 8 rows, finished to BF16: grid (n / 128, rows / 8), four simdgroups.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ling_tfq6_window_dense(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], const device float* X [[buffer(2)]],
    device bfloat* out [[buffer(3)]], const device half* sv [[buffer(4)]], constant LingWindowDense& a [[buffer(7)]],
    uint2 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[8 * 128];
  const uint rb = gid.x, first = gid.y * 8u, n_bc = a.k >> 7;
  if (rb >= (a.n >> 7) || first >= a.rows) return;
  const uint rows = min(8u, a.rows - first);
  const device uint* W = words + ulong(rb) * n_bc * 3072ul;
  const device half* sc = scales + rb * n_bc;
  const device float* x = X + ulong(first) * a.k;
#define LING_WINDOW_ROWS(N) case N: ling_window_rows<N>(W, sc, x, a.k, sg, lane, sums); break;
  switch (rows) {
    LING_WINDOW_ROWS(1u) LING_WINDOW_ROWS(2u) LING_WINDOW_ROWS(3u) LING_WINDOW_ROWS(4u)
    LING_WINDOW_ROWS(5u) LING_WINDOW_ROWS(6u) LING_WINDOW_ROWS(7u) LING_WINDOW_ROWS(8u)
  }
#undef LING_WINDOW_ROWS
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint m = sg; m < rows; m += 4u) {
    const threadgroup float* s = sums + m * 128u + lane;
    float4 v = float4(s[0], s[32], s[64], s[96]);
    tfq6_fwht128_simd4(v, lane, TFQ6_FWHT_SCALE);
    if (a.has_sv != 0u) {
      const device half* q = sv + rb * 128u + lane;
      v *= float4(float(q[0]), float(q[32]), float(q[64]), float(q[96]));
    }
    device bfloat* y = out + ulong(first + m) * a.ldo;
    TF_UNROLL for (uint j = 0u; j < 4u; ++j) {
      const uint i = rb * 128u + lane + 32u * j;
      if (i < a.orig_n) y[i] = bfloat(v[j]);
    }
  }
}

// ROWS rows of two tiles, blocks [from, to): each thread's block sums, for the fold behind the barrier.
template <uint ROWS>
inline void ling_window_blocks(const device uint* W, const device float* X, uint k, uint from, uint to, uint base,
                               uint pass, ushort lane, threadgroup float* sums) {
  // the packed words of the next AHEAD steps are on their way while these are summed; more would spill registers
  constexpr uint TILES = 2u, AHEAD = ROWS <= 5u ? 2u : 1u;
  if (from >= to) return;
  const LingWindowLane c = ling_window_lane<12u>(lane);
  const device float* x = X + (lane & 1u) * 8u;
  LingWindowWords now[AHEAD][TILES];
  TF_UNROLL for (uint i = 0u; i < AHEAD; ++i) TF_UNROLL for (uint t = 0u; t < TILES; ++t)
    now[i][t] = ling_window_words(W, ((from * 8u + i) * 8u + t) * 48u, c);
  for (uint bc = from; bc < to; ++bc) {
    float b[TILES][ROWS];
    TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) b[t][m] = 0.0f;
    for (uint tc = 0u; tc < 8u; tc += AHEAD) {
      LingWindowWords next[AHEAD][TILES];
      TF_UNROLL for (uint i = 0u; i < AHEAD; ++i) TF_UNROLL for (uint t = 0u; t < TILES; ++t)
        next[i][t] = ling_window_words(W, (min(bc * 8u + tc + AHEAD + i, to * 8u - 1u) * 8u + t) * 48u, c);
      TF_UNROLL for (uint i = 0u; i < AHEAD; ++i) {
        LingWindowEight w[TILES];
        TF_UNROLL for (uint t = 0u; t < TILES; ++t) w[t] = ling_window_unpack<12u>(now[i][t], c);
        TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
          const device float4* v = reinterpret_cast<const device float4*>(x + (m * k + bc * 128u + (tc + i) * 16u));
          const float4 x0 = v[0], x1 = v[1];
          TF_UNROLL for (uint t = 0u; t < TILES; ++t) b[t][m] = ling_window_dot(w[t], x0, x1, b[t][m]);
        }
        TF_UNROLL for (uint t = 0u; t < TILES; ++t) now[i][t] = next[i][t];
      }
    }
    TF_UNROLL for (uint m = 0u; m < ROWS; ++m) TF_UNROLL for (uint t = 0u; t < TILES; ++t)
      sums[((m * TILES + t) * pass + bc - base) * 32u + lane] = b[t][m];
  }
}

// Two 16-row tiles a threadgroup, up to 8 rows, for tf_ling_tfq6_split_out_a16_bf16. Grid n / 32, 256 threads.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_window_split(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], const device float* X [[buffer(2)]],
    device float* out [[buffer(3)]], constant LingWindowDense& a [[buffer(7)]],
    uint gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint ROOM = 256u; // block sums a thread keeps; a matrix with more blocks takes several passes
  threadgroup float sums[ROOM * 32u];
  const uint n_bc = a.k >> 7, rb = gid >> 2, tile = gid * 2u, rows = a.rows;
  if (rb >= (a.n >> 7) || rows == 0u || rows > 8u) return;
  const uint pass = min(n_bc, (ROOM / (rows * 2u)) & ~7u);
  const device uint* W = words + (ulong(rb) * n_bc * 64ul + (tile & 7u)) * 48ul;
  const device half* sc = scales + rb * n_bc;
  const float unit = TFQ6_UNIT_TBL[12];
  float acc[2] = {0.0f, 0.0f}; // a simdgroup folds row and tile sg, and sg + 8 when there are more than eight
  for (uint base = 0u; base < n_bc; base += pass) {
    const uint n = min(pass, n_bc - base), from = base + sg * n / 8u, to = base + (sg + 1u) * n / 8u;
    if (base > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
#define LING_WINDOW_ROWS(N) case N: ling_window_blocks<N>(W, X, a.k, from, to, base, pass, lane, sums); break;
    switch (rows) {
      LING_WINDOW_ROWS(1u) LING_WINDOW_ROWS(2u) LING_WINDOW_ROWS(3u) LING_WINDOW_ROWS(4u)
      LING_WINDOW_ROWS(5u) LING_WINDOW_ROWS(6u) LING_WINDOW_ROWS(7u) LING_WINDOW_ROWS(8u)
    }
#undef LING_WINDOW_ROWS
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = sg; q < rows * 2u; q += 8u) {
      const threadgroup float* s = sums + q * pass * 32u + lane;
      for (uint i = 0u; i < n; ++i) acc[q >> 3] = fma(s[i * 32u], float(sc[base + i]) * unit, acc[q >> 3]);
    }
  }
  for (uint q = sg; q < rows * 2u; q += 8u) {
    const float v = acc[q >> 3] + simd_shuffle_xor(acc[q >> 3], 1);
    if ((lane & 1u) == 0u) out[ulong(q >> 1) * a.n + (tile + (q & 1u)) * 16u + (lane >> 1)] = v;
  }
}
