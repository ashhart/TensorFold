
// Prompt: a threadgroup is RR consecutive rows by HG pairs of heads; a simdgroup is one row and PH heads.

// A simdgroup's heads share each key's loads; keys come from device memory, a run's indices four at a time.

// One key for PH heads, lane l holding head l % PH's score: a head whose max rose is rescaled, then each head adds it.

// The steps and their order are tf_attn_update's, so each head's sums carry the decode kernel's bits.
inline void tf_attn_pkey(thread TfAccN<TF_ATTN_PH>& s, thread const float (*q)[16], TfKey k, float scale, uint lane) {
  float x[16], v[TF_ATTN_PH];
  tf_attn_x16(k, x);
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    v[hh] = 0.0f;
    for (uint i = 0; i < 16; ++i) v[hh] = tf_attn_step(v[hh], q[hh][i], x[i]);
  }
  const float w = tf_attn_reduce2(v[0], v[1], lane) * scale;
  if (TF_CTL == 1 && simd_any(w != w)) return;
  const uint mine = lane % TF_ATTN_PH;
  float mm = s.m[0];
  for (uint hh = 1; hh < TF_ATTN_PH; ++hh) mm = mine == hh ? s.m[hh] : mm;
  const bool rise = w > mm;
  if (simd_any(rise)) {
    const float a = TF_ATTN_EXP(mm - w);
    for (uint hh = 0; hh < TF_ATTN_PH; ++hh)
      if (simd_broadcast(rise ? 1u : 0u, hh) != 0) {
        const float ah = simd_broadcast(a, hh);
        s.l[hh] = s.l[hh] * ah;
        for (uint i = 0; i < 16; ++i) s.acc[hh][i] = s.acc[hh][i] * ah;
        s.m[hh] = simd_broadcast(w, hh);
      }
    mm = rise ? w : mm;
  }
  const float p = TF_ATTN_EXP(w - mm);
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    const float ph = simd_broadcast(p, hh);
    s.l[hh] = s.l[hh] + ph;
    for (uint i = 0; i < 16; ++i) s.acc[hh][i] = fma(ph, x[i], s.acc[hh][i]);
  }
  s.n += 1;
}

template <typename T>
[[kernel, max_total_threads_per_threadgroup(32 * TF_ATTN_RR * TF_ATTN_HG)]] void tf_dsv41_attn_pre(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint ra = sg / TF_ATTN_HG, r = tg.x * TF_ATTN_RR + ra;
  const uint h0 = (tg.y * TF_ATTN_HG + sg % TF_ATTN_HG) * TF_ATTN_PH;
  if (r >= a.rows || h0 >= a.heads) return;
  const TfAttnMeta m = M[r];
  const float scale = (TF_CTL == 5 && ra == 1) ? a.scale * 1.0000001f : a.scale;
  float q[TF_ATTN_PH][16];
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh) {
    const ulong at = (ulong(r) * a.heads + h0 + hh) * (TF_ATTN_D / 8) + 2 * lane;
    tf_attn_x16(TfKey{Q[at], Q[at + 1]}, q[hh]);
  }
  TfAccN<TF_ATTN_PH> s;
  tf_attn_zero(s);
  const int lo = max(max(m.pos - int(TF_ATTN_WIN) + 1, 0), m.p2 != 0 ? 0 : m.wlo);
  const device uint4* wk = W + ulong(m.wofs + lo - m.wbase) * (TF_ATTN_D / 8) + 2 * lane;
  for (int t = lo; t <= m.pos; ++t, wk += TF_ATTN_D / 8) tf_attn_pkey(s, q, TfKey{wk[0], wk[1]}, scale, lane);
  const device int4* ix = (const device int4*)(I + ulong(r) * TF_ATTN_SEL);
  const device uint4* ck = C + ulong(m.cofs) * (TF_ATTN_D / 8) + 2 * lane;
  for (uint run = 0; run < TF_ATTN_NCH - 1; ++run) {
    if (int(run * TF_ATTN_RUN) >= m.ncomp) break;
    const int end = min(m.ncomp, int((run + 1) * TF_ATTN_RUN));
    TfAccN<TF_ATTN_PH> c;
    tf_attn_zero(c);
    for (int j = int(run * TF_ATTN_RUN); j < end; j += 4) {
      const int4 iv = ix[j / 4];
      for (uint u = 0; u < 4; ++u) {
        const int jj = j + int(u);
        if (jj >= end || iv[u] < 0 || (TF_CTL == 2 && jj == m.ncomp - 1)) continue;
        const device uint4* kp = ck + uint(iv[u]) * (TF_ATTN_D / 8);
        tf_attn_pkey(c, q, TfKey{kp[0], kp[1]}, scale, lane);
      }
    }
    if (c.n == 0) continue;
    for (uint hh = 0; hh < TF_ATTN_PH; ++hh) tf_attn_join(s, hh, c.m[hh], c.l[hh], c.acc[hh]);
  }
  #pragma unroll
  for (uint hh = 0; hh < TF_ATTN_PH; ++hh)
    tf_attn_store(s, hh, SK[h0 + hh], CS + ulong(m.pos) * 64, O + (ulong(r) * a.heads + h0 + hh) * TF_ATTN_D, lane);
}

template [[host_name("tf_dsv41_attn_dec_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec<bfloat, false>) tf_dsv41_attn_dec<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_f32")]] [[kernel]] decltype(tf_dsv41_attn_dec<float, false>) tf_dsv41_attn_dec<float, false>;
template [[host_name("tf_dsv41_attn_dec_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec<bfloat, true>) tf_dsv41_attn_dec<bfloat, true>;
template [[host_name("tf_dsv41_attn_dec_pf_f32")]] [[kernel]] decltype(tf_dsv41_attn_dec<float, true>) tf_dsv41_attn_dec<float, true>;
template [[host_name("tf_dsv41_attn_pre_bf16")]] [[kernel]] decltype(tf_dsv41_attn_pre<bfloat>) tf_dsv41_attn_pre<bfloat>;
template [[host_name("tf_dsv41_attn_pre_f32")]] [[kernel]] decltype(tf_dsv41_attn_pre<float>) tf_dsv41_attn_pre<float>;
template [[host_name("tf_dsv41_attn_dec_segs_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs<bfloat, false>) tf_dsv41_attn_dec_segs<bfloat, false>;
template [[host_name("tf_dsv41_attn_dec_segs_pf_bf16")]] [[kernel]] decltype(tf_dsv41_attn_dec_segs<bfloat, true>) tf_dsv41_attn_dec_segs<bfloat, true>;


// Prompt CSA2 attention on Metal 4 NAX tensor units, 16 heads x 512 dims a TG: bf16 QK, two-part bf16 PV, sink, RoPE.
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

namespace tf_csa2_nax {
using namespace metal;
using namespace mpp::tensor_ops;

#define TF_NAX_UNROLL _Pragma("clang loop unroll(full)")

template <typename T>
using frag = vec<T, 8>;

inline short2 frag_home(ushort l) {
  return short2(short((l & 8) + ((l & 1) << 2)), short(((l & 16) >> 2) | ((l >> 1) & 3)));
}

template <typename T>
inline void frag_get(thread frag<T>& f, const device T* p, int ld, int r, int c, short2 home) {
  const device T* q = p + (r + home.y) * ld + (c + home.x);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) f[e] = q[(e >> 2) * 8 * ld + (e & 3)];
}

template <typename O>
inline void frag_put(thread const frag<float>& f, device O* p, int ld, int r, int c, short2 home) {
  device O* q = p + (r + home.y) * ld + (c + home.x);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) q[(e >> 2) * 8 * ld + (e & 3)] = O(f[e]);
}

template <bool TA, bool TB>
inline void mma_16x32(thread frag<float>& lo, thread frag<float>& hi,
                      thread const frag<bfloat>& a, thread const frag<bfloat>& b0,
                      thread const frag<bfloat>& b1) {
  constexpr auto shape = matmul2d_descriptor(
      16, 32, 16, TA, TB, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(left)>,
      metal::remove_addrspace_t<decltype(right)>, float>();
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
    left[e] = a[e];
    right[e] = b0[e];
    right[8 + e] = b1[e];
    acc[e] = lo[e];
    acc[8 + e] = hi[e];
  }
  op.run(left, right, acc);
  TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
    lo[e] = acc[e];
    hi[e] = acc[8 + e];
  }
}

inline float row_max(float v) {
  v = max(v, simd_shuffle_xor(v, ushort(1)));
  return max(v, simd_shuffle_xor(v, ushort(8)));
}

inline float row_sum(float v) {
  v += simd_shuffle_xor(v, ushort(1));
  return v + simd_shuffle_xor(v, ushort(8));
}

inline const device bfloat* key_at(const device bfloat* W, const device bfloat* C, int k) {
  return (k >= 0) ? (C + ulong(k) * 512ul) : (W + ulong(max(-k - 2, 0)) * 512ul);
}
}  // namespace tf_csa2_nax

template <typename T>
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dsv41_attn_pre_nax(
    TF_ATTN_ARGS, uint2 tg [[threadgroup_position_in_grid]],
    uint s [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using namespace tf_csa2_nax;
  constexpr float NO_SCORE = -3.4028234663852886e38f;
  const uint row = tg.y;
  const uint h0 = tg.x * 16u;
  if (row >= a.rows || h0 >= a.heads) return;

  const device bfloat* Q_bf = reinterpret_cast<const device bfloat*>(Q);
  const device bfloat* W_bf = reinterpret_cast<const device bfloat*>(W);
  const device bfloat* C_bf = reinterpret_cast<const device bfloat*>(C);
  const TfAttnMeta meta = M[row];
  const int lo = max(meta.pos - int(TF_ATTN_WIN) + 1, 0);
  const int nwin = meta.pos - lo + 1;
  const int nkeys = nwin + meta.ncomp;
  const int w_start = meta.wofs + lo - meta.wbase;
  const device int* picks = I + ulong(row) * TF_ATTN_SEL;

  threadgroup float partial[4][32][16];
  threadgroup int keyrow[32];

  const int d0 = int(s) * 128;
  const short2 home = frag_home(ushort(lane));
  frag<bfloat> q[8];
  TF_NAX_UNROLL for (short t = 0; t < 8; ++t) {
    frag_get(q[t], Q_bf + (ulong(row) * a.heads + h0) * 512ul + d0, 512, 0, 16 * t, home);
  }
  frag<float> acc[4][2];
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) acc[c][0] = acc[c][1] = frag<float>(0.0f);
  float m[2] = {NO_SCORE, NO_SCORE};
  float l[2] = {0.0f, 0.0f};

  for (int j0 = 0; j0 < nkeys; j0 += 32) {
    if (s == 0u) {
      const int j = j0 + int(lane);
      int k = -1;
      if (j < nwin) {
        k = -(w_start + j) - 2;
      } else if (j < nkeys) {
        const int iv = picks[j - nwin];
        k = (iv >= 0) ? (meta.cofs + iv) : -1;
      }
      keyrow[lane] = k;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    frag<float> lo_s = frag<float>(0.0f), hi_s = frag<float>(0.0f);
    const device bfloat* kr[4];
    TF_NAX_UNROLL for (short i = 0; i < 4; ++i) {
      kr[i] = key_at(W_bf, C_bf, keyrow[8 * i + home.y]) + d0 + home.x;
    }
    TF_NAX_UNROLL for (short t = 0; t < 8; ++t) {
      const frag<bfloat> b0 = frag<bfloat>(
          *reinterpret_cast<const device bfloat4*>(kr[0] + 16 * t),
          *reinterpret_cast<const device bfloat4*>(kr[1] + 16 * t));
      const frag<bfloat> b1 = frag<bfloat>(
          *reinterpret_cast<const device bfloat4*>(kr[2] + 16 * t),
          *reinterpret_cast<const device bfloat4*>(kr[3] + 16 * t));
      mma_16x32<false, true>(lo_s, hi_s, q[t], b0, b1);
    }
    TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
      partial[s][lane][e] = lo_s[e];
      partial[s][lane][8 + e] = hi_s[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sc[16];
    TF_NAX_UNROLL for (short i = 0; i < 16; ++i) {
      const float v = ((partial[0][lane][i] + partial[1][lane][i]) +
                       partial[2][lane][i]) + partial[3][lane][i];
      const int col = (i < 8 ? 0 : 16) + home.x + (i & 3);
      sc[i] = (keyrow[col] != -1) ? (v * a.scale) : NO_SCORE;
    }

    float factor[2];
    TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
      float bmax = NO_SCORE;
      TF_NAX_UNROLL for (short i = 0; i < 4; ++i) bmax = max(bmax, max(sc[4 * h + i], sc[8 + 4 * h + i]));
      const float new_max = max(m[h], row_max(bmax));
      factor[h] = (m[h] > NO_SCORE) ? precise::exp(m[h] - new_max) : 0.0f;
      m[h] = new_max;
    }

    frag<bfloat> p1[2], p2[2];
    float bsum[2] = {0.0f, 0.0f};
    TF_NAX_UNROLL for (short i = 0; i < 16; ++i) {
      const short e = i & 7, h = e >> 2, kb = (i < 8) ? 0 : 1;
      const float p = (sc[i] > NO_SCORE) ? precise::exp(sc[i] - m[h]) : 0.0f;
      bsum[h] += p;
      const bfloat b1 = bfloat(p);
      p1[kb][e] = b1;
      p2[kb][e] = bfloat(p - float(b1));
    }
    TF_NAX_UNROLL for (short h = 0; h < 2; ++h) l[h] = l[h] * factor[h] + row_sum(bsum[h]);
    if (!simd_all(factor[0] == 1.0f && factor[1] == 1.0f)) {
      TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
        TF_NAX_UNROLL for (short e = 0; e < 8; ++e) {
          acc[c][0][e] *= factor[e >> 2];
          acc[c][1][e] *= factor[e >> 2];
        }
      }
    }

    TF_NAX_UNROLL for (short kb = 0; kb < 2; ++kb) {
      const device bfloat* va = key_at(W_bf, C_bf, keyrow[16 * kb + home.y]) + d0 + home.x;
      const device bfloat* vb = key_at(W_bf, C_bf, keyrow[16 * kb + home.y + 8]) + d0 + home.x;
      TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
        const frag<bfloat> v0 = frag<bfloat>(
            *reinterpret_cast<const device bfloat4*>(va + 32 * c),
            *reinterpret_cast<const device bfloat4*>(vb + 32 * c));
        const frag<bfloat> v1 = frag<bfloat>(
            *reinterpret_cast<const device bfloat4*>(va + 32 * c + 16),
            *reinterpret_cast<const device bfloat4*>(vb + 32 * c + 16));
        mma_16x32<false, false>(acc[c][0], acc[c][1], p1[kb], v0, v1);
        mma_16x32<false, false>(acc[c][0], acc[c][1], p2[kb], v0, v1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float scale_out[2];
  TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
    const float sk = SK[h0 + home.y + 8 * h];
    const float top = (sk > m[h]) ? sk : m[h];
    const float af = (m[h] > NO_SCORE) ? precise::exp(m[h] - top) : 0.0f;
    const float es = precise::exp(sk - top);
    const float den = fma(l[h], af, es);
    scale_out[h] = af / den;
  }

  const device float* cs = CS + ulong(meta.pos) * 64ul;
  device T* obase = O + (ulong(row) * a.heads + h0) * 512ul + d0;
  TF_NAX_UNROLL for (short c = 0; c < 4; ++c) {
    TF_NAX_UNROLL for (short j = 0; j < 2; ++j) {
      frag<float> o = acc[c][j];
      TF_NAX_UNROLL for (short e = 0; e < 8; ++e) o[e] *= scale_out[e >> 2];
      // Inverse RoPE on the last 64 dims (448..511 -> s == 3 && c >= 2).
      if (s == 3u && c >= 2) {
        const int pr0 = (32 * c + 16 * j - 64 + home.x) >> 1;
        const float c0 = cs[pr0], s0 = cs[32 + pr0];
        const float c1 = cs[pr0 + 1], s1 = cs[33 + pr0];
        TF_NAX_UNROLL for (short h = 0; h < 2; ++h) {
          const short b = 4 * h;
          const float x0 = o[b], x1 = o[b + 1], x2 = o[b + 2], x3 = o[b + 3];
          o[b]     = fma(x0, c0,  x1 * s0);
          o[b + 1] = fma(x1, c0, -(x0 * s0));
          o[b + 2] = fma(x2, c1,  x3 * s1);
          o[b + 3] = fma(x3, c1, -(x2 * s1));
        }
      }
      frag_put(o, obase, 512, 0, 32 * c + 16 * j, home);
    }
  }
}

template [[host_name("tf_dsv41_attn_pre_nax_bf16")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax<bfloat>) tf_dsv41_attn_pre_nax<bfloat>;
template [[host_name("tf_dsv41_attn_pre_nax_f32")]] [[kernel]] decltype(tf_dsv41_attn_pre_nax<float>) tf_dsv41_attn_pre_nax<float>;
#endif
