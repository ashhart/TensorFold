// TF_DSV41_EXL3_ROUND: dense mcg sums as rn(sum x w), one fp32 rounding; follows the exact lane's unit source.
struct TfDsv41X3rArgs { uint rows, k, n, g0; };

// One thread, before the digits: no row flagged, and the wide kernel's indirect grid at n columns by no rows.
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_dsv41_x3r_clear(device uint* flags [[buffer(0)]], device uint* cnt [[buffer(1)]],
                         constant TfDsv41X3rArgs& a [[buffer(2)]], uint lane [[thread_index_in_simdgroup]]) {
  if (lane != 0u) return;
  for (uint row = 0u; row < a.rows; ++row) flags[row] = 0u;
  cnt[0] = a.n; cnt[1] = 0u; cnt[2] = 1u;
}

// One (512 k, row) a threadgroup: x * 2^24 as 4 int8 digits; a row with Inf, NaN or |x| >= 127.5 is flagged, listed.
[[kernel, max_total_threads_per_threadgroup(32)]]
void tf_dsv41_x3r_prep(const device ushort* X [[buffer(0)]], device uint* D [[buffer(1)]],
                        constant TfDsv41X3rArgs& a [[buffer(2)]], device atomic_uint* flags [[buffer(3)]],
                        device atomic_uint* cnt [[buffer(4)]], device uint* list [[buffer(5)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.y, K = a.k, bb = 32u * tg.x + lane, g = row >> 4, full = a.rows >> 4;
  const uint tm16 = g < full ? 4u : (((a.rows & 15u) + 3u) >> 2);
  uint bad = 0u;
  if (bb < (K >> 4)) {
    const device ushort* xr = X + ulong(row) * K;
    uint dig[4][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 16u; ++j) {
      const uint h = xr[16u * bb + j], e = (h >> 10) & 31u, m = h & 1023u;
      const uint xi = e ? ((m | 1024u) << (min(e, 21u) - 1u)) : m;   // |x| * 2^24 when |x| < 128
      bad |= uint(e >= 22u || xi > 0x7F7F7F7Fu);
      int v = (h >> 15) ? -int(xi) : int(xi);
      #pragma clang loop unroll(full)
      for (uint d = 0u; d < 4u; ++d) {
        const int c = int(char(v & 255));
        dig[d][j >> 2] |= uint(c & 255) << (8u * (j & 3u));
        v = (v - c) >> 8;
      }
    }
    #pragma clang loop unroll(full)
    for (uint d = 0u; d < 4u; ++d) {
      const ulong at = (ulong(g) * 64ul + ulong(tf_dsv41_x3x_drow(row & 15u, d, tm16))) * K + 16u * bb;
      device uint* o = D + at / 4ul;
      o[0] = dig[d][0]; o[1] = dig[d][1]; o[2] = dig[d][2]; o[3] = dig[d][3];
    }
  }
  bad = simd_or(bad);
  // the first threadgroup to flag a row lists it for tf_dsv41_x3r_wide; the list's order changes no sum
  if (lane == 0u && bad != 0u && atomic_fetch_or_explicit(flags + row, 1u, memory_order_relaxed) == 0u)
    list[atomic_fetch_add_explicit(cnt + 1, 1u, memory_order_relaxed)] = row;
}

// 32 columns by one 16-row group a threadgroup: each sum from int8 digit products, rounded once; flagged rows are left.
template <uint HALVES, uint TM16>
inline void tf_dsv41_x3r_impl(const device char* D, const device uchar* trellis_k, device float* sums,
                              constant TfDsv41X3rArgs& a, const device uint* flags, uint2 tg, ushort sg, ushort lane,
                              threadgroup long* part, threadgroup uint* smem) {
  constexpr uint SK = 8u, W32 = 4u * HALVES, RING = 128u * HALVES, E0 = HALVES >> 1, TILE_B = 32u * HALVES;
  constexpr uint U4P = 4u * HALVES, NF = TM16 >> 1, NB = (TM16 + 1u) >> 1;
  constexpr int TM = int(16u * TM16);
  const uint w0 = 32u * tg.x, K = a.k, k_tiles = K >> 4, steps = k_tiles / SK, k_sg = uint(sg) * steps;
  const uint grp = a.g0 + tg.y;
  const short2 home = tf_exl3_nax_frag_home(lane);
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint p0 = (4u * hy + ((hx & 4u) >> 1)) * 8u + 2u * (hx >> 3);
  const uint start0 = ((p0 >> 1) * HALVES + E0 + RING - 16u) % RING, s0 = start0 >> 5, rs = 32u - (start0 & 31u);
  const uint s1 = (s0 + 1u == W32) ? 0u : s0 + 1u, s2 = (s1 + 1u == W32) ? 0u : s1 + 1u;
  const uint s3 = (s2 + 1u == W32) ? 0u : s2 + 1u, s4 = (s3 + 1u == W32) ? 0u : s3 + 1u;
  const device uchar* r0 = trellis_k + ulong(tg.x) * ulong(k_tiles) * ulong(TILE_B) + ulong(k_sg) * ulong(TILE_B);
  threadgroup uint* st = smem + uint(sg) * (4u * W32);
  using namespace mpp::tensor_ops;
  constexpr auto shape =
      matmul2d_descriptor(TM, 32, 16, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      reinterpret_cast<device int8_t*>(const_cast<device char*>(D + ulong(grp) * 64ul * K)),
      dextents<int32_t, 2>(int(K), TM));
  auto a0 = tA.slice<16, TM>(0, 0);
  auto rl = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  auto rh = op.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
  using Right = metal::remove_addrspace_t<decltype(rl)>;
  auto c0 = op.template get_destination_cooperative_tensor<decltype(a0), Right, int32_t>();
  auto c1 = op.template get_destination_cooperative_tensor<decltype(a0), Right, int32_t>();
  #pragma clang loop unroll(full)
  for (ushort e = 0; e < c0.get_capacity(); ++e) { c0[e] = 0; c1[e] = 0; }
  // the decode fills right element i as weight (k hx + (i & 3), column hy + 8 ((i >> 2) & 1) + 16 (i >> 3))
  bool lay = true;
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < 16; ++i) {
    const auto ix = rl.get_multidimensional_index(i);
    lay = lay && uint(ix[0]) == hx + (i & 3u) && uint(ix[1]) == hy + 8u * ((i >> 2) & 1u) + 16u * (i >> 3);
  }
  // a right element lands in other threads' sums: one thread's unknown layout voids the whole simdgroup's
  lay = simd_and(uint(lay)) != 0u;
  int k_off = int(16u * k_sg);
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
        const long u = val(4u * NF, e) + (val(4u * NF + 1u, e) << 16);
        lay = simd_and(uint(lay)) != 0u;
        const uint2 o = simd_shuffle_xor(uint2(uint(ulong(u)), uint(ulong(u) >> 32)), ushort(16));
        t = u + (long(ulong(o.x) | (ulong(o.y) << 32)) << 8);
      }
      if (!lay) t = 0x7FFFFFFFFFFFFFFFl;
      if (B < NF || hy < 4u) part[b + (e & 3u) + (e >= 4 ? 16u : 0u)] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint row = 16u * grp + 8u * B + uint(sg);
    if (row < a.rows && (B < NF || sg < 4u) && flags[row] == 0u) {
      long v = 0;
      bool broken = false;
      for (uint o = 0; o < SK; ++o) {
        const long p = part[(o * 8u + uint(sg)) * 32u + lane];
        if (p == 0x7FFFFFFFFFFFFFFFl) broken = true; else v += p;
      }
      bool near;
      // a tensor layout the kernel does not know gives NaN, never a wrong finite sum
      const float y = tf_dsv41_x3x_round(v, 0.0f, near);
      sums[ulong(row) * a.n + w0 + lane] = broken ? as_type<float>(0x7FC0DEADu) : y;
    }
  }
}

#define TF_DSV41_X3R(H, T)                                                                            \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_dsv41_x3r_##H##_##T(                     \
      const device char* D [[buffer(0)]], const device uchar* W [[buffer(1)]],                        \
      device float* s [[buffer(2)]], constant TfDsv41X3rArgs& a [[buffer(3)]],                        \
      const device uint* f [[buffer(4)]],                                                             \
      uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],        \
      ushort ln [[thread_index_in_simdgroup]]) {                                                      \
    threadgroup union { uint sm[8u * 16u * H]; long pt[8u * 8u * 32u]; } u;                           \
    tf_dsv41_x3r_impl<H, T>(D, W, s, a, f, tg, sg, ln, u.pt, u.sm);                                   \
  }
TF_DSV41_X3R(12, 1) TF_DSV41_X3R(12, 2) TF_DSV41_X3R(12, 3) TF_DSV41_X3R(12, 4)
TF_DSV41_X3R(16, 1) TF_DSV41_X3R(16, 2) TF_DSV41_X3R(16, 3) TF_DSV41_X3R(16, 4)
