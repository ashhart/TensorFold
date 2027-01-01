// TFQ6 products of a window at the rates of Ling's pack: the shared kernels' sums, with a shorter unpacking.

struct LingWindowLane {
  uint m0a, m1a, m0b, m1b; // the hash constants of this thread's two states
  uint word;               // the first of the two stream words; thread 0 has the seed before its one
  uint left, right;        // shifts that join them
  uint extra, extra_shift; // where the added bits lie
  bool first;
};

template <uint R2>
inline LingWindowLane ling_window_lane(ushort lane) {
  constexpr uint STEP = (R2 & 1u) ? 6u : 8u;
  const bool odd = (lane & 1u) != 0u;
  const uint at = 14u + STEP + 2u * STEP * lane;
  LingWindowLane c;
  c.m0a = odd ? 0x3C6EF373u : 0x6A09E667u;
  c.m1a = odd ? 0x1F83D9ABu : 0x510E527Fu;
  c.m0b = odd ? 0xA54FF53Bu : 0xBB67AE85u;
  c.m1b = odd ? 0x5BE0CD19u : 0x9B05688Du;
  c.word = max(at >> 5, 1u) - 1u;
  c.left = at & 31u;
  // the lowest bits of the joined word are never read, so a shift of 31 stands for one of 32
  c.right = min(32u - c.left, 31u);
  c.extra = 4u * STEP / 2u + (R2 == 5u ? lane >> 2 : uint(lane));
  c.extra_shift = R2 == 5u ? (lane & 3u) * 2u : 0u;
  c.first = lane == 0u;
  return c;
}

struct LingWindowEight {
  half4 a, b;
};

/// The packed words that eight neighbouring weights are made from.
struct LingWindowWords {
  uint2 pair;
  uint extra;
};

inline LingWindowWords ling_window_words(const device uint* W, uint at, LingWindowLane c) {
  return LingWindowWords{uint2(*reinterpret_cast<const device packed_uint2*>(W + at + c.word)), W[at + c.extra]};
}

// Eight neighbouring weights of a 16x16 tile, as exact FP16 integers.
template <uint R2>
inline LingWindowEight ling_window_unpack(LingWindowWords words, LingWindowLane c) {
  static_assert(R2 == 5u || R2 == 12u, "a rate of Ling's pack");
  constexpr uint STEP = (R2 & 1u) ? 6u : 8u, LOW = 0x0F0F0F0Fu, EVEN = 0x00FF00FFu, ONE = 0x64006400u;
  const uint2 pair = words.pair;
  const uint u = (select(pair.x, TFQ6_SEED, c.first) << c.left) | (select(pair.y, pair.x, c.first) >> c.right);
  const uint x0 = u >> 14u, x1 = extract_bits(u, 14u - STEP, 18u);
  const uint r0 = insert_bits(u >> 21u, x0, 11u, 7u), r1 = insert_bits(extract_bits(u, 21u - STEP, 11u), x1, 11u, 7u);
  const uint a0 = x0 * c.m0a, b0 = r0 * c.m1a, a1 = x1 * c.m0b, b1 = r1 * c.m1b;
  // a byte less 15 times its high half is the sum of its halves
  const uint h0 = ((a0 >> 4) & LOW) + ((b0 >> 4) & LOW), h1 = ((a1 >> 4) & LOW) + ((b1 >> 4) & LOW);
  uint n0 = a0 + b0 - h0 * 15u, n1 = a1 + b1 - h1 * 15u;
  const uint f = words.extra;
  if (R2 == 5u) {
    n0 += ((f >> c.extra_shift) & 0x01010101u) * 12u;
    n1 += ((f >> (c.extra_shift + 1u)) & 0x01010101u) * 12u;
  } else {
    n0 = n0 * 3u + (f & LOW) * 4u;
    n1 = n1 * 3u + ((f >> 4) & LOW) * 4u;
  }
  // 1024 + n as FP16 holds n in its low bits
  const half2 e0 = as_type<half2>((n0 & EVEN) | ONE), o0 = as_type<half2>(((n0 >> 8) & EVEN) | ONE);
  const half2 e1 = as_type<half2>((n1 & EVEN) | ONE), o1 = as_type<half2>(((n1 >> 8) & EVEN) | ONE);
  constexpr half LESS = R2 == 5u ? 1060.0h : 1144.0h;
  return LingWindowEight{half4(e0.x, o0.x, e0.y, o0.y) - LESS, half4(e1.x, o1.x, e1.y, o1.y) - LESS};
}

/// The same from a tile that starts `at` words into W.
template <uint R2>
inline LingWindowEight ling_window_eight(const device uint* W, uint at, LingWindowLane c) {
  return ling_window_unpack<R2>(ling_window_words(W, at, c), c);
}

// One expert, ROWS rows, two 16-row tiles a threadgroup: PARTS sums of BLOCKS blocks, shared out to simdgroups.
template <uint PARTS, uint BLOCKS, uint ROWS>
inline void ling_window_parts(const device uint* W, const device half* sc, const device half* X, uint first_tile, ushort sg,
                              ushort n_sg, ushort lane, threadgroup float* sums) {
  constexpr uint TILES = 2u, K = PARTS * BLOCKS * 128u;
  const LingWindowLane c = ling_window_lane<5u>(lane);
  const float unit = TFQ6_UNIT_TBL[5] * 4.0f;
  const device half* x = X + (lane & 1u) * 8u;
  for (uint p = sg; p < PARTS; p += n_sg) {
    float acc[TILES][ROWS];
    TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) acc[t][m] = 0.0f;
    for (uint bc = p * BLOCKS; bc < (p + 1u) * BLOCKS; ++bc) {
      float4 h[TILES][ROWS];
      TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) h[t][m] = 0.0f;
      TF_UNROLL2 for (uint tc = 0u; tc < 8u; ++tc) {
        LingWindowEight w[TILES];
        TF_UNROLL for (uint t = 0u; t < TILES; ++t) w[t] = ling_window_eight<5u>(W, (bc * 64u + tc * 8u + first_tile + t) * 20u, c);
        TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
          const ulong2 v = *reinterpret_cast<const device ulong2*>(x + (m * K + bc * 128u + tc * 16u));
          const float4 x0 = float4(as_type<half4>(v.x)), x1 = float4(as_type<half4>(v.y));
          TF_UNROLL for (uint t = 0u; t < TILES; ++t)
            h[t][m] = fma(float4(w[t].b), x1, fma(float4(w[t].a), x0, h[t][m]));
        }
      }
      const float scale = float(sc[bc]) * unit;
      TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
        const float4 v = h[t][m];
        acc[t][m] = fma((v.x + v.y) + (v.z + v.w), scale, acc[t][m]);
      }
    }
    TF_UNROLL for (uint t = 0u; t < TILES; ++t) TF_UNROLL for (uint m = 0u; m < ROWS; ++m) {
      const float v = acc[t][m] + simd_shuffle_xor(acc[t][m], 1);
      if ((lane & 1u) == 0u) sums[(m * PARTS + p) * 32u + t * 16u + (lane >> 1)] = v;
    }
  }
}

// The expert's rows, up to four for one reading of its weights, to `out`, `stride` values apart.
template <uint PARTS, uint BLOCKS>
inline void ling_window_expert(const device uint* W, const device half* sc, const device half* X, uint rows, uint first_tile,
                               device float* out, uint stride, ushort sg, ushort n_sg, ushort lane, threadgroup float* sums) {
  constexpr uint K = PARTS * BLOCKS * 128u;
  for (uint r = 0u; r < rows; r += 4u) {
    const uint n = min(4u, rows - r);
    const device half* x = X + r * K;
    if (r > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
#define LING_WINDOW_ROWS(N) case N: ling_window_parts<PARTS, BLOCKS, N>(W, sc, x, first_tile, sg, n_sg, lane, sums); break;
    switch (n) { LING_WINDOW_ROWS(1u) LING_WINDOW_ROWS(2u) LING_WINDOW_ROWS(3u) LING_WINDOW_ROWS(4u) }
#undef LING_WINDOW_ROWS
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m = sg; m < n; m += n_sg) {
      const threadgroup float* s = sums + m * PARTS * 32u + lane;
      float t = s[0];
      TF_UNROLL for (uint p = 1u; p < PARTS; ++p) t += s[p * 32u];
      out[(r + m) * stride + first_tile * 16u + lane] = t;
    }
  }
}

// Gate and up of every slot: grid (N / 32, 1, 2 * slots).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_tfq6_window_gate_up(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]], const device uint* slots [[buffer(3)]],
    const device uint* nslots [[buffer(4)]], const device half* x_gate [[buffer(5)]],
    const device half* x_up [[buffer(6)]], device float* out [[buffer(7)]], constant Tfq6MoeArgs& a [[buffer(8)]],
    uint3 gid [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort n_sg [[simdgroups_per_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[4 * 8 * 32];
  const uint slot = gid.z >> 1, up = gid.z & 1u, rb = gid.x >> 2, n_bc = a.K >> 7;
  if (slot >= nslots[0]) return;
  const uint first = slots[3u * slot + 1u], rows = slots[3u * slot + 2u];
  const Tfq6ExpertDesc d = descs[slots[3u * slot]];
  const device uint* W = words + (up ? d.u_w_off : d.g_w_off) + ulong(rb) * n_bc * 1280ul;
  const device half* X = (up != 0u && (d.flags & 1u) == 0u ? x_up : x_gate) + ulong(first) * a.K;
  device float* y = out + (ulong(up) * a.n_pairs + first) * a.N + rb * 128u;
  ling_window_expert<8u, 4u>(W, scales + (up ? d.u_sc_off : d.g_sc_off) + rb * n_bc, X, rows, (gid.x & 3u) * 2u, y, a.N, sg, n_sg, lane, sums);
}

// Down of every slot: grid (K / 32, 1, slots).
[[kernel, max_total_threads_per_threadgroup(160)]] void tf_ling_tfq6_window_down(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    const device Tfq6ExpertDesc* descs [[buffer(2)]], const device uint* slots [[buffer(3)]],
    const device uint* nslots [[buffer(4)]], const device half* act [[buffer(5)]], device float* out [[buffer(6)]],
    constant Tfq6MoeArgs& a [[buffer(7)]], uint3 gid [[threadgroup_position_in_grid]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort n_sg [[simdgroups_per_threadgroup]],
    ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sums[4 * 5 * 32];
  const uint slot = gid.z, rb = gid.x >> 2, n_bc = a.N >> 7;
  if (slot >= nslots[0]) return;
  const uint first = slots[3u * slot + 1u], rows = slots[3u * slot + 2u];
  const Tfq6ExpertDesc d = descs[slots[3u * slot]];
  const device uint* W = words + d.d_w_off + ulong(rb) * n_bc * 1280ul;
  ling_window_expert<5u, 2u>(W, scales + d.d_sc_off + rb * n_bc, act + ulong(first) * a.N, rows, (gid.x & 3u) * 2u,
                             out + ulong(first) * a.K + rb * 128u, a.K, sg, n_sg, lane, sums);
}
