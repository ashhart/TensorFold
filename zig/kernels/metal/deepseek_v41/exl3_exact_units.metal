// TF_DSV41_EXL3_EXACT (docs/dsv41-exl3-exact-proof.md): dense mcg sums in main's walk's bits; after exl3_nax.
struct TfDsv41X3xArgs { uint rows, k, n, tm16, w, cap, pad0, pad1; };

// Digit row of (row R, base-256 digit d) in a tile of 16 * tm16: lane class hy owns rows hy + 8h.
inline uint tf_dsv41_x3x_drow(uint R, uint d, uint tm16) {
  const uint nf = tm16 >> 1;
  if (R < 8u * nf) return (R & 7u) + 8u * (d + 4u * (R >> 3));
  // a last half block of 4 rows splits a row's digits over hy and hy ^ 4
  return (R - 8u * nf) + 4u * (d & 1u) + 8u * (4u * nf + (d >> 1));
}

// One (slice, row) a threadgroup: x * 2^24 as 4 balanced int8 digits, and rowS[row * W + s] (the proof's 5).
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_dsv41_x3x_prep(const device ushort* X [[buffer(0)]], device uint* D [[buffer(1)]],
                        constant TfDsv41X3xArgs& a [[buffer(2)]], device float* rowS [[buffer(3)]],
                        device uint* cnt [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint tlam[2][128];
  threadgroup uint torb[128];
  threadgroup float tsb[128], tsd[128];
  const uint W = a.w, s = tg.x, row = tg.y, K = a.k, blocks = K >> 4;
  const uint b0 = (blocks * s) / W, b1 = (blocks * (s + 1u)) / W, n = 4u * (b1 - b0);
  if (row == 0u && s == 0u && lane == 0u) { cnt[0] = 0u; cnt[1] = 1u; cnt[2] = 1u; }
  const float M = float(W - 1u - s), fs = 2.0f * (M + 1.0f) + 2.0f + 0.5f * M * (M + 1.0f) + M;
  ulong lam[4] = {0ul, 0ul, 0ul, 0ul};
  uint orb[4] = {0u, 0u, 0u, 0u};
  float sb[4] = {0.0f, 0.0f, 0.0f, 0.0f}, sd[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const device ushort* xr = X + ulong(row) * K;
  for (uint bb = b0 + lane; bb < b1; bb += 32u) {
    uint dig[4][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
      const uint h = xr[16u * bb + j], e = (h >> 10) & 31u, m = h & 1023u;
      const uint xi = e ? ((m | 1024u) << (min(e, 21u) - 1u)) : m;   // |x| * 2^24 when |x| < 128
      const bool bad = e >= 22u || xi > 0x7F7F7F7Fu;                 // Inf, NaN or |x| >= 127.5: rowS is +inf
      int v = (h >> 15) ? -int(xi) : int(xi);
      #pragma clang loop unroll(full)
      for (uint d = 0u; d < 4u; ++d) {
        const int c = int(char(v & 255));
        dig[d][j >> 2] |= uint(c & 255) << (8u * (j & 3u));
        v = (v - c) >> 8;
      }
      // the walk's chain of this element: lane class q, its place l of n in the chain (the proof's section 1)
      const uint qq = (j & 7u) >> 1, l = 4u * (bb - b0) + (j & 1u) + 2u * (j >> 3);
      const float rem = float(n - 1u - l), fx = float(xi);
      const float bco = 4.0f * rem + 10.0f + fs, aco = 0.5f * (rem + 1.0f) * (rem + 2.0f);
      const float tb = bco * fx, td = (aco + bco) * fx;
      lam[qq] += ulong(n - l) * ulong(xi); orb[qq] |= xi;
      sb[qq] += bad ? INFINITY : tb * tb; sd[qq] += bad ? INFINITY : td * td;
    }
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 4u; ++d) {
      device uint* o = D + (ulong(tf_dsv41_x3x_drow(row, d, a.tm16)) * K + 16u * bb) / 4u;
      o[0] = dig[d][0]; o[1] = dig[d][1]; o[2] = dig[d][2]; o[3] = dig[d][3];
    }
  }
  for (uint i = 0u; i < 4u; ++i) {
    tlam[0][4u * lane + i] = uint(lam[i]); tlam[1][4u * lane + i] = uint(lam[i] >> 32);
    torb[4u * lane + i] = orb[i]; tsb[4u * lane + i] = sb[i]; tsd[4u * lane + i] = sd[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v = 0.0f;
  if (lane < 4u) {
    ulong cl = 0ul; uint co = 0u; float cb = 0.0f, cd = 0.0f;
    for (uint i = lane; i < 128u; i += 4u) {
      cl += ulong(tlam[0][i]) | (ulong(tlam[1][i]) << 32); co |= torb[i]; cb += tsb[i]; cd += tsd[i];
    }
    // the chain's low sums stay exact when they fit 24 bits of its products' common grid (the proof's lemma 4)
    const bool dirty = cl > (ulong(co & (0u - co)) << 33);
    v = dirty ? cd : cb;
  }
  v += simd_shuffle_xor(v, ushort(1));
  v += simd_shuffle_xor(v, ushort(2));
  if (lane == 0u) rowS[row * W + s] = v;
}

// 2^e for -126 <= e <= 127 from its bits: a product with it is exact, whatever precision math functions have.
inline float tf_dsv41_x3x_pow2(int e) { return as_type<float>(uint(127 + e) << 23); }

// S (units of 2^-37) rounded once, ties to even; near: not proven main's sum, E bounding main's error (section 6).
inline float tf_dsv41_x3x_round(long s, float E, thread bool& near) {
  const bool neg = s < 0, sure = E < 1.0f;
  const ulong v = neg ? ulong(-s) : ulong(s);
  near = !sure;
  if (v == 0ul) return 0.0f;
  const int drop = 40 - int(clz(v));
  if (drop <= 0) { const float r = float(uint(v)) * 0x1p-37f; return neg ? -r : r; }
  ulong keep = v >> drop;
  const ulong rem = v & ((1ul << drop) - 1ul), hb = 1ul << (drop - 1);
  const ulong dist = rem > hb ? rem - hb : hb - rem;
  near = !sure && !(float(dist) > E && tf_dsv41_x3x_pow2(drop - 2) > E);
  if (rem > hb || (rem == hb && (keep & 1ul))) ++keep;
  const float r = float(uint(keep)) * tf_dsv41_x3x_pow2(drop - 37);
  return neg ? -r : r;
}

template <uint HALVES, uint TM16>
inline void tf_dsv41_x3x_impl(const device char* D, const device uchar* trellis_k, device float* sums,
                              const device float* rowS, const device float* colW, device atomic_uint* cnt,
                              device uint* list, constant TfDsv41X3xArgs& a, uint tg_x, ushort sg, ushort lane,
                              threadgroup long* part, threadgroup uint* smem) {
  constexpr uint SK = 8u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES;
  constexpr uint U4P = 4u * HALVES, NF = TM16 >> 1, NB = (TM16 + 1u) >> 1;
  constexpr int TM = int(16u * TM16);
  const uint w0 = 32u * tg_x, K = a.k, k_tiles = K >> 4, steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const short2 home = tf_exl3_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING, s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : s0 + 1u, s2 = (s1 + 1u == W32) ? 0u : s1 + 1u;
  const uint s3 = (s2 + 1u == W32) ? 0u : s2 + 1u, s4 = (s3 + 1u == W32) ? 0u : s3 + 1u;
  const device uchar* r0 = trellis_k + ulong(tg_x) * ulong(k_tiles) * ulong(TILE_B) + ulong(k_sg) * ulong(TILE_B);
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
  using namespace mpp::tensor_ops;
  constexpr auto shape =
      matmul2d_descriptor(TM, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      reinterpret_cast<device int8_t*>(const_cast<device char*>(D)), dextents<int32_t, 2>(int(K), TM));
  auto a0 = tA.slice<16, TM>(0, 0);
  auto rl = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto rh = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  using Right = metal::remove_addrspace_t<decltype(rl)>;
  auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), Right, int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), Right, int32_t>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) { c0[e] = 0; c1[e] = 0; }
  int k_off = int(16u * k_sg);
  // one K tile: the 16 x 32 weights times 2^13 as two balanced int8 digits, each against the x digit rows
  auto one = [&](const threadgroup uint* t) {
    half r[16];
    tf_exl3_nax_decode<HALVES, true>(t, W32, s0, s1, s2, s3, s4, rs, r);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) {
      const short n = short(r[i] * half(8192.0h));
      const char lo = char(n & 255);
      rl[i] = lo; rh[i] = char(short(n - short(lo)) >> 8);
    }
    auto s = tA.slice<16, TM>(k_off, 0);
    op.run(s, rl, c0); op.run(s, rh, c1);
    k_off += 16;
  };
  const device uint4* rp = reinterpret_cast<const device uint4*>(r0);
  uint4 q0 = (U4P >= 32u || lane < U4P) ? rp[lane] : uint4(0u);
  uint4 q1 = (U4P > 32u && lane < (U4P - 32u)) ? rp[32u + lane] : uint4(0u);
  for (uint step = 0u; step < steps; step += 2u) {
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4P >= 32u || lane < U4P) sp[lane] = q0;
    if (U4P > 32u && lane < (U4P - 32u)) sp[32u + lane] = q1;
    r0 += 2u * TILE_B;
    if (step + 2u < steps) {
      const device uint4* np = reinterpret_cast<const device uint4*>(r0);
      if (U4P >= 32u || lane < U4P) q0 = np[lane];
      if (U4P > 32u && lane < (U4P - 32u)) q1 = np[32u + lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    one(st); one(st + 2u * W32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
  }
  // element (digit row hy + 8h, column hx + (e & 3) + 16 (e >= 4)) of this lane, checked against the API's index
  bool lay = true;
  auto val = [&](uint h, uint e) -> long {
    const ushort at = ushort(16u * (h >> 1) + 4u * (h & 1u) + (e & 3u) + (e >= 4u ? 8u : 0u));
    const auto ix = c0.get_multidimensional_index(at);
    lay = lay && uint(ix[0]) == hx + (e & 3u) + (e >= 4u ? 16u : 0u) && uint(ix[1]) == hy + 8u * h;
    return long(c0[at]) + (long(c1[at]) << 8);
  };
  #pragma clang loop unroll(full)
  for (uint B = 0; B < NB; ++B) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = (uint(sg) * 8u + hy) * 32u + hx;
    #pragma clang loop unroll(full)
    for (ushort e = 0; e < 8; ++e) {
      long t = 0;
      if (B < NF) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4u; ++d) t += val(4u * B + d, e) << (8u * d);
      } else {
        // the half block: this lane has digits 0 and 2 (hy < 4) or 1 and 3 of row hy & 3, lane ^ 16 the others
        const long u = val(4u * NF, e) + (val(4u * NF + 1u, e) << 16);
        // the other half comes from lane ^ 16, which stores nothing itself: its layout check must hold here too
        lay = simd_and(uint(lay)) != 0u;
        const uint2 o = simd_shuffle_xor(uint2(uint(ulong(u)), uint(ulong(u) >> 32)), ushort(16));
        t = u + (long(ulong(o.x) | (ulong(o.y) << 32)) << 8);
      }
      if (!lay) t = 0x7FFFFFFFFFFFFFFFl;
      if (B < NF || hy < 4u) part[b + (e & 3u) + (e >= 4 ? 16u : 0u)] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = 8u * B + uint(sg);
    if (row < a.rows && (B < NF || sg < 4u)) {
      long v = 0;
      bool broken = false;
      for (uint o = 0; o < SK; ++o) {
        const long p = part[(o * 8u + uint(sg)) * 32u + lane];
        broken = broken || p == 0x7FFFFFFFFFFFFFFFl;
        v += p;
      }
      const uint col = w0 + lane;
      bool near;
      // E = 1.01 * 2^-48 * ||coef o x 2^24|| * ||w 2^13||: the bound of the proof's section 5 in units of 2^-37
      float sx = 0.0f;
      for (uint i = 0u; i < a.w; ++i) sx += rowS[row * a.w + i];
      const float cert = sqrt(sx) * 0x1p-48f * 1.01f * colW[col];
      // an infinite row sum or column norm is no certificate: said here, not left to inf * 0 being NaN
      const bool open = broken || !lay || !isfinite(sx) || !isfinite(colW[col]);
      const float E = open ? INFINITY : cert;
      sums[ulong(row) * a.n + col] = tf_dsv41_x3x_round(broken ? 0l : v, E, near);
      // a sum not proven to round as main's is listed for exl3_exact_walk.metal's kernel
      if (near) {
        const uint i = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed);
        if (i < a.cap) list[i] = (row << 20) | col;
      }
    }
  }
}

#define TF_DSV41_X3X(H, T)                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_x3x_##H##_##T(                     \
      const device char* D [[buffer(0)]], const device uchar* W [[buffer(1)]],                        \
      device float* s [[buffer(2)]], constant TfDsv41X3xArgs& a [[buffer(3)]],                        \
      const device float* rx [[buffer(4)]], const device float* cw [[buffer(5)]],                     \
      device atomic_uint* cnt [[buffer(6)]], device uint* list [[buffer(7)]],                         \
      uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],         \
      ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup union { uint sm[8u * 16u * H]; long pt[8u * 8u * 32u]; } u;                           \
    tf_dsv41_x3x_impl<H, T>(D, W, s, rx, cw, cnt, list, a, tg, sg, ln, u.pt, u.sm);                   \
  }
TF_DSV41_X3X(12, 1) TF_DSV41_X3X(12, 2) TF_DSV41_X3X(12, 3) TF_DSV41_X3X(12, 4)
TF_DSV41_X3X(16, 1) TF_DSV41_X3X(16, 2) TF_DSV41_X3X(16, 3) TF_DSV41_X3X(16, 4)
