// DeepSeek V4.1 CSA2 attention over one shared latent row (key and value), as a decode launch or a prompt launch.

// Key order, whatever the launch: the window by absolute position ascending, then selected rows in index order.

// Five chunks: the window, then the selected rows in runs of 128 (a negative index is skipped).

// A chunk is an fp32 online softmax from zero state, one key at a time; chunks with keys join in order, then the sink.
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)

#ifndef TF_CTL
#define TF_CTL 0
#endif

#ifndef TF_DSV41_TURBO
#define TF_DSV41_TURBO 0
#endif
#if TF_DSV41_TURBO
#define TF_ATTN_EXP(x) exp(x)
#else
#define TF_ATTN_EXP(x) precise::exp(x)
#endif

#define TF_ATTN_D 512u
#define TF_ATTN_WIN 128u
#define TF_ATTN_SEL 512u
#define TF_ATTN_RUN 128u
#define TF_ATTN_NCH 5u
#define TF_ATTN_DNCH 10u
#define TF_ATTN_DRUN 64u
#define TF_ATTN_HS 1u
#define TF_ATTN_KU 2u
#define TF_ATTN_RR 2u
#define TF_ATTN_HG 4u
#define TF_ATTN_PH 2u
#define TF_ATTN_NEG (-1e30f)

struct TfAttnArgs {
  uint rows, heads;
  float scale;
  uint pad;
};

// A row's record (ints): position, window row base, window base position (-1: ring of 128), cache row base, count.

// `rope` is added to the position for the RoPE row alone (a draft row's window holds one key at position 0).
struct TfAttnMeta {
  // `wlo` floors a chain row's window; a tree row (p2: count << 16 | ancestor mask) holds its base position there.
  int pos, wofs, wbase, cofs, ncomp, rope, wlo, p2;
};

// One lane's 16 dims of a key: 32 bytes of bf16.
struct TfKey {
  uint4 a, b;
};

struct TfQ {
  float v[TF_ATTN_HS][16];
};

// A chunk's softmax state of HS heads: running max, sum, weighted sum, and how many keys it has met.
template <uint HS>
struct TfAccN {
  float m[HS];
  float l[HS];
  float acc[HS][16];
  uint n;
};
typedef TfAccN<TF_ATTN_HS> TfAcc;

// The two bf16 halves of a word widened through the bfloat type (exact: a bf16 value is an fp32 value).
inline float tf_attn_lo(uint w) { return float(as_type<bfloat2>(w).x); }
inline float tf_attn_hi(uint w) { return float(as_type<bfloat2>(w).y); }

inline void tf_attn_x16(TfKey k, thread float* x) {
  for (uint j = 0; j < 4; ++j) {
    x[2 * j] = tf_attn_lo(k.a[j]);
    x[2 * j + 1] = tf_attn_hi(k.a[j]);
    x[8 + 2 * j] = tf_attn_lo(k.b[j]);
    x[8 + 2 * j + 1] = tf_attn_hi(k.b[j]);
  }
}

template <uint HS>
inline void tf_attn_zero(thread TfAccN<HS>& s) {
  for (uint hh = 0; hh < HS; ++hh) {
    s.m[hh] = TF_ATTN_NEG;
    s.l[hh] = 0.0f;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = 0.0f;
  }
  s.n = 0;
}

// The lane's 16 q dims of each head.
inline void tf_attn_loadq(thread TfQ& q, const device uint4* Q, uint r, uint h0, uint heads, uint lane,
                          const device float* CS = nullptr, int rope_pos = 0, bool fuse_rope = false) {
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
    const ulong at = (ulong(r) * heads + h0 + hh) * (TF_ATTN_D / 8) + 2 * lane;
    tf_attn_x16(TfKey{Q[at], Q[at + 1]}, q.v[hh]);
    if (fuse_rope && lane >= 28) {
      const device float* cs = CS + ulong(rope_pos) * 64;
      for (uint i = 0; i < 16; i += 2) {
        const uint pr = 8 * (lane - 28) + i / 2;
        const float c = cs[pr], sn = cs[32 + pr];
        const float x0 = q.v[hh][i], x1 = q.v[hh][i + 1];
        q.v[hh][i] = float(bfloat(x0 * c - x1 * sn));
        q.v[hh][i + 1] = float(bfloat(x0 * sn + x1 * c));
      }
    }
  }
}

inline float tf_attn_step(float acc, float q, float k) {
  const float r = fma(q, k, acc);
  return TF_CTL == 3 ? float(half(r)) : r;
}

// Online softmax, one key: the max moves only upward, and then l and acc are rescaled by exp(old - new).
inline void tf_attn_update(thread TfAcc& s, uint hh, float sc, thread const float* x) {
  if (TF_CTL == 1 && sc != sc) return;
  float m = s.m[hh];
  if (sc > m) {
    const float a = TF_ATTN_EXP(m - sc);
    s.l[hh] = s.l[hh] * a;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = s.acc[hh][i] * a;
    s.m[hh] = sc;
    m = sc;
  }
  const float p = TF_ATTN_EXP(sc - m);
  s.l[hh] = s.l[hh] + p;
  for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(p, x[i], s.acc[hh][i]);
}

// One lane's partial dot of a key with q: its 16 FMAs in dim order.
inline float tf_attn_dot(thread const float* q, TfKey k) {
  float x[16];
  tf_attn_x16(k, x);
  float v = 0.0f;
  for (uint i = 0; i < 16; ++i) v = tf_attn_step(v, q[i], x[i]);
  return v;
}

// The two lane sums of two keys added across the simdgroup in the adjacent-pair order; lane l ends holding key l & 1.
inline float tf_attn_reduce2(float v0, float v1, uint lane) {
  const bool b0 = (lane & 1u) != 0;
  float w = (b0 ? v1 : v0) + simd_shuffle_xor(b0 ? v0 : v1, 1);
  for (uint m = 2; m < 32; m *= 2) w += simd_shuffle_xor(w, m);
  return w;
}

// Two keys: the scores in the fixed lane order, then softmax key by key; a block that never raises the max shares exps.
inline void tf_attn_batch(thread TfAcc& s, thread const TfQ& q, thread const TfKey* k, uint valid, float scale,
                          uint lane) {
  float x0[16], x1[16];
  tf_attn_x16(k[0], x0);
  tf_attn_x16(k[1], x1);
  float v0 = 0.0f, v1 = 0.0f;
  for (uint i = 0; i < 16; ++i) {
    v0 = tf_attn_step(v0, q.v[0][i], x0[i]);
    v1 = tf_attn_step(v1, q.v[0][i], x1[i]);
  }
  const float w = tf_attn_reduce2(v0, v1, lane) * scale;
  const bool mine = ((valid >> (lane & 1u)) & 1u) != 0;
  if (!simd_any(mine && w > s.m[0])) {
    const float p = TF_ATTN_EXP(w - s.m[0]);
    if (valid & 1u) {
      const float p0 = simd_broadcast(p, 0);
      s.l[0] = s.l[0] + p0;
      for (uint i = 0; i < 16; ++i) s.acc[0][i] = fma(p0, x0[i], s.acc[0][i]);
      s.n += 1;
    }
    if (valid & 2u) {
      const float p1 = simd_broadcast(p, 1);
      s.l[0] = s.l[0] + p1;
      for (uint i = 0; i < 16; ++i) s.acc[0][i] = fma(p1, x1[i], s.acc[0][i]);
      s.n += 1;
    }
    return;
  }
  if (valid & 1u) { tf_attn_update(s, 0, simd_broadcast(w, 0), x0); s.n += 1; }
  if (valid & 2u) { tf_attn_update(s, 0, simd_broadcast(w, 1), x1); s.n += 1; }
}

inline uint tf_attn_window_row(thread const TfAttnMeta& m, int t) {
  return uint(m.wofs + (m.wbase < 0 ? (t & int(TF_ATTN_WIN - 1)) : t - m.wbase));
}

// The window keys at positions t .. t + KU - 1 (those past the row's own position are absent).
inline uint tf_attn_load_window(thread TfKey* k, const device uint4* W, thread const TfAttnMeta& m, int lo, int t,
                                uint lane) {
  uint valid = 0;
  for (uint u = 0; u < TF_ATTN_KU; ++u) {
    const bool ok = t + int(u) <= m.pos;
    const ulong at = ulong(tf_attn_window_row(m, ok ? t + int(u) : lo)) * (TF_ATTN_D / 8) + 2 * lane;
    k[u] = TfKey{W[at], W[at + 1]};
    valid |= (ok ? 1u : 0u) << u;
  }
  return valid;
}

// The selected rows i .. i + KU - 1 of a run ending at `end`: their key registers, and a bit for each that exists.
template <typename IP>
inline uint tf_attn_load_selected(thread TfKey* k, const device uint4* C, IP I,
                                  thread const TfAttnMeta& m, int i, int end, uint lane) {
  uint valid = 0;
  for (uint u = 0; u < TF_ATTN_KU; ++u) {
    const int j = i + int(u);
    const int idx = j < end ? I[j] : -1;
    const bool ok = idx >= 0 && !(TF_CTL == 2 && j == m.ncomp - 1);
    const ulong at = ulong(ok ? m.cofs + idx : m.cofs) * (TF_ATTN_D / 8) + 2 * lane;
    k[u] = TfKey{C[at], C[at + 1]};
    valid |= (ok ? 1u : 0u) << u;
  }
  return valid;
}

// Selected run `run` (0..3) into a zeroed state; PF loads the next step's keys before this step's math.

// `I` is the row's index list, staged in threadgroup memory.
template <bool PF = false, typename IP = const device int*>
inline void tf_attn_selected(thread TfAcc& s, thread const TfQ& q, const device uint4* C, IP I,
                             thread const TfAttnMeta& m, uint run, float scale, uint lane) {
  const int end = min(m.ncomp, int((run + 1) * TF_ATTN_RUN));
  if (PF) {
    int i = int(run * TF_ATTN_RUN);
    if (i >= end) return;
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    for (; i < end; i += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const uint vn = i + int(TF_ATTN_KU) < end ? tf_attn_load_selected(kn, C, I, m, i + int(TF_ATTN_KU), end, lane) : 0u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int i = int(run * TF_ATTN_RUN); i < end; i += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

// The window chunk of a decode row; PF loads the next step's keys before this step's math.
template <bool PF = false>
inline void tf_attn_window_slice(thread TfAcc& s, thread const TfQ& q, const device uint4* W, thread const TfAttnMeta& m,
                                 int lo, int t0, int hi, float scale, uint lane) {
  if (t0 > hi) return;
  if (PF) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_window(k, W, m, lo, t0, lane);
    if (hi < m.pos && t0 + 1 > hi) valid &= 1u;
    for (int t = t0; t <= hi; t += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const int tn = t + int(TF_ATTN_KU);
      uint vn = tn <= hi ? tf_attn_load_window(kn, W, m, lo, tn, lane) : 0u;
      if (hi < m.pos && tn + 1 > hi) vn &= 1u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int t = t0; t <= hi; t += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_window(k, W, m, lo, t, lane);
    if (hi < m.pos && t + 1 > hi) valid &= 1u;
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

template <bool PF = false, typename IP = const device int*>
inline void tf_attn_selected_range(thread TfAcc& s, thread const TfQ& q, const device uint4* C, IP I,
                                   thread const TfAttnMeta& m, int i0, int end, float scale, uint lane) {
  if (i0 >= end) return;
  if (PF) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_selected(k, C, I, m, i0, end, lane);
    for (int i = i0; i < end; i += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const uint vn = i + int(TF_ATTN_KU) < end ? tf_attn_load_selected(kn, C, I, m, i + int(TF_ATTN_KU), end, lane) : 0u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int i = i0; i < end; i += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_selected(k, C, I, m, i, end, lane);
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

inline void tf_attn_window_tree(thread TfAcc& s, thread const TfQ& q, const device uint4* W, thread const TfAttnMeta& m,
                                int lo, float scale, uint lane) {
  (void)lo;
  const uint mask = uint(m.p2) & 0xFFFFu;
  const uint tn = (uint(m.p2) >> 16u) & 0xFFFFu;
  int ks[2];
  uint cnt = 0u;
  for (uint k = 0u; k < tn; ++k) {
    if (((mask >> k) & 1u) == 0u) continue;
    ks[cnt++] = m.wlo + int(k);
    if (cnt == 2u) {
      TfKey tk[2];
      for (uint u = 0u; u < 2u; ++u) {
        const ulong at = ulong(m.wofs + (ks[u] - m.wbase)) * (TF_ATTN_D / 8) + 2 * lane;
        tk[u] = TfKey{W[at], W[at + 1]};
      }
      tf_attn_batch(s, q, tk, 3u, scale, lane);
      cnt = 0u;
    }
  }
  if (cnt == 1u) {
    TfKey tk[2];
    const ulong at = ulong(m.wofs + (ks[0] - m.wbase)) * (TF_ATTN_D / 8) + 2 * lane;
    tk[0] = TfKey{W[at], W[at + 1]};
    tk[1] = tk[0];
    tf_attn_batch(s, q, tk, 1u, scale, lane);
  }
}

template <bool PF = false>
inline void tf_attn_window(thread TfAcc& s, thread const TfQ& q, const device uint4* W, thread const TfAttnMeta& m,
                           float scale, uint lane) {
  const int lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.p2 != 0 ? 0 : m.wlo);
  if (m.p2 != 0) {
    const int hi = m.wlo - 1;
    tf_attn_window_slice<PF>(s, q, W, m, lo, lo, hi, scale, lane);
    tf_attn_window_tree(s, q, W, m, lo, scale, lane);
    return;
  }
  if (PF) {
    TfKey k[TF_ATTN_KU];
    uint valid = tf_attn_load_window(k, W, m, lo, lo, lane);
    for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
      TfKey kn[TF_ATTN_KU];
      const int tn = t + int(TF_ATTN_KU);
      const uint vn = tn <= m.pos ? tf_attn_load_window(kn, W, m, lo, tn, lane) : 0u;
      tf_attn_batch(s, q, k, valid, scale, lane);
      for (uint u = 0; u < TF_ATTN_KU; ++u) k[u] = kn[u];
      valid = vn;
    }
    return;
  }
  for (int t = lo; t <= m.pos; t += int(TF_ATTN_KU)) {
    TfKey k[TF_ATTN_KU];
    const uint valid = tf_attn_load_window(k, W, m, lo, t, lane);
    tf_attn_batch(s, q, k, valid, scale, lane);
  }
}

// A chunk's (max, sum, weighted sum) joined to the running result of head hh: both rescaled to the larger max.
template <uint HS>
inline void tf_attn_join(thread TfAccN<HS>& t, uint hh, float mc, float lc, thread const float* ac) {
  const float nm = mc > t.m[hh] ? mc : t.m[hh];
  const float a = TF_ATTN_EXP(t.m[hh] - nm);
  const float b = TF_ATTN_EXP(mc - nm);
  const float l1 = t.l[hh] * a;
  const float l2 = lc * b;
  t.l[hh] = l1 + l2;
  for (uint i = 0; i < 16; ++i) {
    const float x1 = t.acc[hh][i] * a;
    const float x2 = ac[i] * b;
    t.acc[hh][i] = x1 + x2;
  }
  t.m[hh] = nm;
}

inline float tf_attn_pow2(int e) { return as_type<float>(uint(e + 127) << 23); }
inline int tf_attn_log2c(float v) {
  const uint b = as_type<uint>(v);
  return int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
}
inline uint tf_attn_e4m3(float a) {
  uint b = as_type<uint>(a);
  b += 0x7FFFFu + ((b >> 20) & 1u);
  return a < 0.015625f ? uint(rint(a * 512.0f)) : (((b >> 23) - 120u) << 3) | ((b >> 20) & 7u);
}
inline float tf_attn_e4m3v(uint c) { return float(as_type<half>(ushort((c & 0x7Fu) << 7))) * 256.0f; }

// Sink, normalisation, inverse RoPE of last 64 dims, and store (optional bit-exact actq + [G=8][R][8][512] transpose).
template <typename T, uint HS>
inline void tf_attn_store_ex(thread TfAccN<HS>& s, uint hh, float sink, const device float* cs, device T* O,
                             uint r, uint h, uint rows, uint heads, bool fuse_oq, uint lane) {
  const float m = s.m[hh];
  const float top = sink > m ? sink : m;
  const float af = TF_ATTN_EXP(m - top);
  const float e = TF_ATTN_EXP(sink - top);
  const float den = fma(s.l[hh], af, e);
  float x[16];
  for (uint i = 0; i < 16; ++i) x[i] = (s.acc[hh][i] * af) / den;
  if (lane >= 28) {
    for (uint i = 0; i < 16; i += 2) {
      const uint pr = 8 * (lane - 28) + i / 2;
      const float c = cs[pr], sn = cs[32 + pr];
      const float ne = fma(x[i], c, x[i + 1] * sn);
      const float no = fma(x[i + 1], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1] = no;
    }
  }
  if (!fuse_oq) {
    device T* out = O + (ulong(r) * heads + h) * TF_ATTN_D;
    for (uint i = 0; i < 16; ++i) out[16 * lane + i] = T(x[i]);
    return;
  }
  float my_amax = 0.0f;
  uint my_bad = 0u;
  for (uint i = 0; i < 16; ++i) {
    const float v = float(bfloat(x[i]));
    x[i] = v;
    my_amax = max(my_amax, fabs(v));
    my_bad |= uint(!isfinite(v));
  }
  const float amax = max(my_amax, simd_shuffle_xor(my_amax, 1));
  const bool bad = (my_bad | simd_shuffle_xor(my_bad, 1)) != 0u;
  const int ex = tf_attn_log2c(max(amax, 1e-4f) * (1.0f / 448.0f));
  const float sc_inv = tf_attn_pow2(-ex);
  const float sc_fwd = tf_attn_pow2(ex);
  const ulong gi = ulong(h >> 3u), hl = ulong(h & 7u);
  device T* out = O + ((gi * ulong(rows) + ulong(r)) * 8ul + hl) * TF_ATTN_D;
  for (uint i = 0; i < 16; ++i) {
    const float v = x[i];
    const float qv = tf_attn_e4m3v(tf_attn_e4m3(min(fabs(v) * sc_inv, 448.0f))) * sc_fwd;
    out[16 * lane + i] = T(bad ? NAN : (signbit(v) ? -qv : qv));
  }
}

// Sink, normalisation, the inverse RoPE of the last 64 dims and the store of a head's row.
template <typename T, uint HS>
inline void tf_attn_store(thread TfAccN<HS>& s, uint hh, float sink, const device float* cs, device T* out, uint lane) {
  const float m = s.m[hh];
  const float top = sink > m ? sink : m;
  const float af = TF_ATTN_EXP(m - top);
  const float e = TF_ATTN_EXP(sink - top);
  const float den = fma(s.l[hh], af, e);
  float x[16];
  for (uint i = 0; i < 16; ++i) x[i] = (s.acc[hh][i] * af) / den;
  if (lane >= 28) {
    for (uint i = 0; i < 16; i += 2) {
      const uint pr = 8 * (lane - 28) + i / 2;
      const float c = cs[pr], sn = cs[32 + pr];
      const float ne = fma(x[i], c, x[i + 1] * sn);
      const float no = fma(x[i + 1], c, -(x[i] * sn));
      x[i] = ne;
      x[i + 1] = no;
    }
  }
  for (uint i = 0; i < 16; ++i) out[16 * lane + i] = T(x[i]);
}

#define TF_ATTN_ARGS                                                                                              \
  const device uint4* Q [[buffer(0)]], const device uint4* W [[buffer(1)]], const device uint4* C [[buffer(2)]], \
      const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],                               \
      const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],     \
      constant TfAttnArgs& a [[buffer(8)]]

// Decode: a threadgroup is one row, HS heads and a simdgroup for each of the five chunks; simdgroup 0 joins them.

// A decode threadgroup's shared memory: the chunks' states, their counts and the staged indices.
struct TfAttnDecShared {
  float tacc[TF_ATTN_NCH][TF_ATTN_HS][TF_ATTN_D];
  float tml[TF_ATTN_NCH][TF_ATTN_HS][2];
  uint tn[TF_ATTN_NCH];
  int tidx[TF_ATTN_SEL];
};

// A selected run's simdgroup first copies its 128 indices to threadgroup memory, so no key load waits on an index load.
template <typename T, bool PF>
inline void tf_attn_dec_row(const device uint4* Q, const device uint4* W, const device uint4* C, const device int* I,
                            const device TfAttnMeta* M, const device float* SK, const device float* CS, device T* O,
                            constant TfAttnArgs& a, uint2 tg, uint sg, uint lane, threadgroup TfAttnDecShared& sh) {
  threadgroup auto& tacc = sh.tacc;
  threadgroup auto& tml = sh.tml;
  threadgroup auto& tn = sh.tn;
  threadgroup auto& tidx = sh.tidx;
  const uint r = tg.x, h0 = tg.y * TF_ATTN_HS;
  if (r >= a.rows || h0 >= a.heads) return;
  if (sg != 0)
    for (uint u = 0; u < TF_ATTN_RUN / 32; ++u) {
      const uint j = (sg - 1) * TF_ATTN_RUN + 32 * u + lane;
      tidx[j] = I[ulong(r) * TF_ATTN_SEL + j];
    }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  const TfAttnMeta m = M[r];
  TfQ q;
  tf_attn_loadq(q, Q, r, h0, a.heads, lane, CS, m.pos + m.rope, (a.pad & 1u) != 0u);
  TfAcc s;
  tf_attn_zero(s);
  if (sg == 0) tf_attn_window<PF>(s, q, W, m, a.scale, lane);
  else tf_attn_selected<PF>(s, q, C, (const threadgroup int*)tidx, m, sg - 1, a.scale, lane);
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    for (uint i = 0; i < 16; ++i) tacc[sg][hh][16 * lane + i] = s.acc[hh][i];
  if (lane < 2 * TF_ATTN_HS) tml[sg][lane / 2][lane % 2] = (lane % 2) ? s.l[lane / 2] : s.m[lane / 2];
  if (lane == 0) tn[sg] = s.n;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint c = 1; c < TF_ATTN_NCH; ++c) {
    if (tn[c] == 0) continue;
    for (uint hh = 0; hh < TF_ATTN_HS; ++hh) {
      float ac[16];
      for (uint i = 0; i < 16; ++i) ac[i] = tacc[c][hh][16 * lane + i];
      tf_attn_join(s, hh, tml[c][hh][0], tml[c][hh][1], ac);
    }
  }
  for (uint hh = 0; hh < TF_ATTN_HS; ++hh)
    tf_attn_store_ex(s, hh, SK[h0 + hh], CS + ulong(m.pos + m.rope) * 64, O, r, h0 + hh, a.rows, a.heads, (a.pad & 2u) != 0u, lane);
  if (TF_CTL == 4 && r == 0 && h0 == 0 && lane == 0) O[ulong(a.rows) * a.heads * TF_ATTN_D] = T(1.0f);
}

template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_NCH)]] void tf_dsv41_attn_dec(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecShared sh;
  tf_attn_dec_row<T, PF>(Q, W, C, I, M, SK, CS, O, a, tg, sg, lane, sh);
}

// Decode rows of several slots in one launch, each over its slot's window and compressed rows; control 6: slot 0's.
template <typename T, bool PF>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_NCH)]] void tf_dsv41_attn_dec_segs(
    const device uint4* Q [[buffer(0)]], const device int* I [[buffer(3)]], const device TfAttnMeta* M [[buffer(4)]],
    const device float* SK [[buffer(5)]], const device float* CS [[buffer(6)]], device T* O [[buffer(7)]],
    constant TfAttnArgs& a [[buffer(8)]], const device TfDsv41Seg* SG [[buffer(9)]],
    const device int* RS [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup TfAttnDecShared sh;
  const TfDsv41Seg s = SG[(TF_CTL == 6 || tg.x >= a.rows) ? 0 : RS[tg.x]];
  tf_attn_dec_row<T, PF>(Q, (const device uint4*)s.window, (const device uint4*)s.comp, I, M, SK, CS, O, a, tg, sg, lane,
                         sh);
}
