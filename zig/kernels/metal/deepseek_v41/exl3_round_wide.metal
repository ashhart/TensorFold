// TF_DSV41_EXL3_ROUND: rn(sum x w) of a row from 64-bit limbs, whatever its halves; after core's walk source.
struct TfDsv41X3rWide { uint k, n, halves, codebook, direct, pad0, pad1, pad2; };

// v > 0 in units of 2^ue rounded once to fp32, ties to even.
inline float tf_dsv41_x3r_rn(ulong v, int ue) {
  const int drop = 40 - int(clz(v));
  if (drop <= 0) return float(uint(v)) * as_type<float>(uint(127 + ue) << 23);
  ulong keep = v >> drop;
  const ulong rem = v & ((1ul << drop) - 1ul), hb = 1ul << (drop - 1);
  if (rem > hb || (rem == hb && (keep & 1ul))) ++keep;
  return float(uint(keep)) * as_type<float>(uint(127 + drop + ue) << 23);
}

// Two limbs of a sum (units of 2^-17 and 2^-37) and its Inf and NaN bits: the fp32 nearest it, or IEEE's answer.
inline float tf_dsv41_x3r_finish(long Hs, long Ls, uint f) {
  float y;
  if ((f & 1u) || (f & 6u) == 6u) y = as_type<float>(0x7FC00000u);
  else if (f & 2u) y = INFINITY;
  else if (f & 4u) y = -INFINITY;
  else {
    // the sum in units of 2^-37 is T * 2^20 + r with 0 <= r < 2^20
    const long T = Hs + (Ls >> 20);
    ulong r = ulong(Ls) & 0xFFFFFul, A = ulong(T);
    const bool neg = T < 0;
    if (neg) { A = ulong(-T); if (r) { A -= 1ul; r = 0x100000ul - r; } }
    if (A == 0ul && r == 0ul) y = 0.0f;
    else {
      y = A < (1ul << 43) ? tf_dsv41_x3r_rn((A << 20) | r, -37) : tf_dsv41_x3r_rn((A << 1) | ulong(r != 0ul), -18);
      if (neg) y = -y;
    }
  }
  return y;
}

// One (column, row) a threadgroup, the row listed or (direct) the grid's; NaN, Inf * 0, both Infs: NaN; one Inf: it.
[[kernel, max_total_threads_per_threadgroup(32)]] void tf_dsv41_x3r_wide(
    const device ushort* x [[buffer(0)]],
    const device uchar* trellis_k [[buffer(1)]],
    device float* sums [[buffer(2)]],
    constant TfDsv41X3rWide& a [[buffer(3)]],
    const device uint* list [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup uint th[2][32], tl[2][32], tf[32];
  const uint col = tg.x, row = a.direct ? tg.y : list[tg.y], q = lane & 3u, slice = lane >> 2u;
  const uint blocks = a.k >> 4u, H = a.halves;
  const uint p0 = ((col & 7u) << 5u) + (q << 3u) + ((col >> 3u) & 1u) * 4u;
  const uint b0 = (blocks * slice) / 8u, b1 = (blocks * (slice + 1u)) / 8u;
  const ulong tb = 16ul * H;
  const device uchar* base_n = trellis_k + (ulong(col >> 5u) * ulong(blocks) * 2ul + ulong((col >> 4u) & 1u)) * tb;
  const device ushort* xrow = x + ulong(row) * a.k + 2u * q;
  long sh = 0, sl = 0;
  uint fl = 0u;
  for (uint bb = b0; bb < b1; ++bb) {
    const device ushort* tile = reinterpret_cast<const device ushort*>(base_n + ulong(bb) * 2ul * tb);
    const device ushort* xr = xrow + (bb << 4u);
    for (uint i = 0u; i < 4u; ++i) {
      const uint h = xr[(i & 1u) + 8u * (i >> 1u)], e = (h >> 10) & 31u, m = h & 1023u;
      const ushort state = tf_exl3_walk_general_state(tile, H, p0 + i);
      const long n = long(int(float(tf_exl3_value(state, a.codebook)) * 8192.0f));
      if (e == 31u) {
        const bool neg = ((h >> 15) != 0u) != (n < 0);
        fl |= (m != 0u || n == 0) ? 1u : (neg ? 4u : 2u);
        continue;
      }
      const long mag = e ? long(ulong(m | 1024u) << (e - 1u)) : long(m);
      const long X = (h >> 15) ? -mag : mag;
      sh += (X >> 20) * n;
      sl += (X & 0xFFFFFl) * n;
    }
  }
  th[0][lane] = uint(ulong(sh)); th[1][lane] = uint(ulong(sh) >> 32);
  tl[0][lane] = uint(ulong(sl)); tl[1][lane] = uint(ulong(sl) >> 32);
  tf[lane] = fl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lane != 0u) return;
  long Hs = 0, Ls = 0;
  uint f = 0u;
  for (uint i = 0u; i < 32u; ++i) {
    Hs += long(ulong(th[0][i]) | (ulong(th[1][i]) << 32));
    Ls += long(ulong(tl[0][i]) | (ulong(tl[1][i]) << 32));
    f |= tf[i];
  }
  sums[ulong(row) * a.n + col] = tf_dsv41_x3r_finish(Hs, Ls, f);
}
