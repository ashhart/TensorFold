// Bidirectional rectangular FlashAttention for LTX-2.5 (D=128 and D=64, [T, H, D] layout, shared NAX fragment header).
#include <metal_stdlib>
using namespace metal;
typedef bfloat bfloat16_t;
#if defined(TF_SIMD_FRAGS) && (__METAL_VERSION__ < 400)
#define TF_GLM_M3_FAST 1
#endif
#include "../nax.h"

struct Ltx2AttnParams {
  int l_q;
  int l_kv;
  int n_q;
  int n_kv;
  int q_stride;
  int k_stride;
  int v_stride;
  int o_stride;
  int q_hstride;
  int k_hstride;
  int v_hstride;
  int o_hstride;
  float scale;
};

namespace ltx2_attn {
using namespace tfp;

constant constexpr float kMasked = -3.402823466e+38f;
constant constexpr float kLog2e = 1.44269504089f;

// Fold one fragment's 16 columns into r[2] (rows home.y and home.y + 8) for online softmax max or sum.
template <bool MAX>
inline void row_fold(thread const frag<float>& f, thread float (&r)[2]) {
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const short b = 4 * h;
    float t = MAX ? max(max(f[b], f[b + 1]), max(f[b + 2], f[b + 3])) : (f[b] + f[b + 1]) + (f[b + 2] + f[b + 3]);
    const float u = simd_shuffle_xor(t, ushort(1));
    t = MAX ? max(t, u) : t + u;
    const float w = simd_shuffle_xor(t, ushort(8));
    t = MAX ? max(t, w) : t + w;
    r[h] = MAX ? max(r[h], t) : r[h] + t;
  }
}

// P x V multiply-accumulate: tensor-unit MMA by default, full FP32 FMAs when TF_ATTN_PV_FP32 is enabled on M5.
inline void attention_pv(thread frag<float>& lo, thread frag<float>& hi, thread const frag<float>& p,
                         thread const frag<bfloat>& v0, thread const frag<bfloat>& v1, ushort lane) {
#if defined(TF_ATTN_PV_FP32) && !defined(TF_SIMD_FRAGS)
  TF_UNROLL
  for (ushort k = 0; k < 16; k++) {
    const ushort pl = (lane & 22) | ((k >> 2) & 1) | ((k >> 3) << 3);
    const ushort vl = ((k & 3) << 1) | ((k & 4) << 2) | (lane & 9);
    const float p0 = simd_shuffle(p[k & 3], pl), p1 = simd_shuffle(p[4 + (k & 3)], pl);
    TF_UNROLL
    for (ushort c = 0; c < 4; c++) {
      const float a = simd_shuffle(float(v0[4 * (k >> 3) + c]), vl);
      const float b = simd_shuffle(float(v1[4 * (k >> 3) + c]), vl);
      lo[c] = fma(p0, a, lo[c]);
      hi[c] = fma(p0, b, hi[c]);
      lo[4 + c] = fma(p1, a, lo[4 + c]);
      hi[4 + c] = fma(p1, b, hi[4 + c]);
    }
  }
#else
  (void)lane;
  mma_16x32<false, false>(lo, hi, p, v0, v1);
#endif
}

// One 64-query block of one head, bidirectional online softmax over 32-key blocks for head_dim DH (64 or 128).
template <int DH, bool AQ, bool AK>
inline void bidir_nax(const device bfloat* Q, const device bfloat* K, const device bfloat* V, device bfloat* O,
                      constant Ltx2AttnParams& p, uint3 tg, uint sg, uint lane) {
  constexpr int BQ = 64, BK = 32, ND = DH / 16;
  if (p.l_q <= 0 || p.l_kv <= 0 || p.n_q <= 0 || p.n_kv <= 0 || (p.n_q % p.n_kv) != 0) return;
  if (int(tg.y) >= p.n_q) return;
  const int qs = p.q_stride, ks = p.k_stride, vs = p.v_stride, os = p.o_stride;
  const int kv = int(tg.y) / (p.n_q / p.n_kv);
  const int q_block = int(tg.x) * BQ;
  const int tm = 16 * int(sg);
  const int q_rows = p.l_q - (q_block + tm);
  const bool last_q = (q_block + BQ) > p.l_q;
  const int blocks = (p.l_kv + BK - 1) / BK;
  Q += long(tg.y) * p.q_hstride + long(q_block + tm) * qs;
  K += long(kv) * p.k_hstride;
  V += long(kv) * p.v_hstride;
  O += long(tg.y) * p.o_hstride + long(q_block + tm) * os;
  const float scale2 = p.scale * kLog2e;
  const short2 home = frag_home(ushort(lane));

  frag<float> acc[ND];
  TF_UNROLL
  for (short i = 0; i < ND; i++) acc[i] = frag<float>(0);
  float top[2] = {kMasked, kMasked}, total[2] = {0.0f, 0.0f};

  for (int kb = 0; kb < blocks; kb++) {
    const int k_rem = p.l_kv - kb * BK;
    const bool last_k = k_rem < BK;
    frag<float> s[2] = {frag<float>(0), frag<float>(0)};
    TF_UNROLL
    for (short d = 0; d < ND; d++) {
      frag<bfloat> q, k0, k1;
      if (!AQ && last_q) {
        frag_get_in(q, Q, qs, 0, 16 * d, home, q_rows, DH);
      } else {
        frag_get(q, Q, qs, 0, 16 * d, home);
      }
      if (!AK && last_k) {
        frag_get_t_in(k0, K, ks, 0, 16 * d, home, k_rem, DH);
        frag_get_t_in(k1, K, ks, 16, 16 * d, home, k_rem, DH);
      } else {
        frag_get_t(k0, K, ks, 0, 16 * d, home);
        frag_get_t(k1, K, ks, 16, 16 * d, home);
      }
      mma_16x32<false, true>(s[0], s[1], q, k0, k1);
    }
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) s[f][e] *= scale2;
    }
    if (!AK && last_k) {
      TF_UNROLL
      for (short f = 0; f < 2; f++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          s[f][e] = (16 * f + home.x + TF_COL(e)) < k_rem ? s[f][e] : kMasked;
        }
      }
    }

    float top_new[2] = {top[0], top[1]};
    row_fold<true>(s[0], top_new);
    row_fold<true>(s[1], top_new);
    TF_UNROLL
    for (short f = 0; f < 2; f++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        s[f][e] = s[f][e] == kMasked ? 0.0f : metal::precise::exp2(s[f][e] - top_new[e >> 2]);
      }
    }
    float scale_old[2];
    TF_UNROLL
    for (short h = 0; h < 2; h++) {
      scale_old[h] = top[h] == kMasked ? 0.0f : metal::precise::exp2(top[h] - top_new[h]);
      top[h] = top_new[h];
      total[h] = total[h] * scale_old[h];
    }
    row_fold<false>(s[0], total);
    row_fold<false>(s[1], total);
    TF_UNROLL
    for (short i = 0; i < ND; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * scale_old[e >> 2];
    }
    simdgroup_barrier(mem_flags::mem_none);

    TF_UNROLL
    for (short d = 0; d < ND; d += 2) {
      if (ND == 8 && d == 4) {
        threadgroup_barrier(mem_flags::mem_none);
      }
      TF_UNROLL
      for (short k = 0; k < 2; k++) {
        frag<bfloat> v0, v1;
        if (!AK && last_k) {
          frag_get_in(v0, V, vs, 16 * k, 16 * d, home, k_rem, DH);
          frag_get_in(v1, V, vs, 16 * k, 16 * d + 16, home, k_rem, DH);
        } else {
          frag_get(v0, V, vs, 16 * k, 16 * d, home);
          frag_get(v1, V, vs, 16 * k, 16 * d + 16, home);
        }
        attention_pv(acc[d], acc[d + 1], s[k], v0, v1, ushort(lane));
      }
    }
    K += long(BK) * ks;
    V += long(BK) * vs;
  }

  threadgroup_barrier(mem_flags::mem_none);
  if (q_rows <= 0) return;
  float inv[2];
  TF_UNROLL
  for (short h = 0; h < 2; h++) inv[h] = total[h] > 0.0f ? (1.0f / total[h]) : 0.0f;
  TF_UNROLL
  for (short i = 0; i < ND; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * inv[e >> 2];
  }
  if (!AQ && last_q) {
    TF_UNROLL
    for (short i = 0; i < ND; i++) frag_put_in(acc[i], O, os, 0, 16 * i, home, q_rows, DH);
  } else {
    TF_UNROLL
    for (short i = 0; i < ND; i++) frag_put(acc[i], O, os, 0, 16 * i, home);
  }
}

}  // namespace ltx2_attn

#define LTX2_ATTN_KERNEL(NAME, DH, AQ, AK)                                                                         \
  [[max_total_threads_per_threadgroup(128)]] [[kernel]] void NAME(                                                 \
      const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],                                  \
      const device bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],                                        \
      constant Ltx2AttnParams& p [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],                        \
      uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {                        \
    ltx2_attn::bidir_nax<DH, AQ, AK>(Q, K, V, O, p, tg, sg, lane);                                                 \
  }

LTX2_ATTN_KERNEL(ltx2_attn_d128_00, 128, false, false)
LTX2_ATTN_KERNEL(ltx2_attn_d128_01, 128, false, true)
LTX2_ATTN_KERNEL(ltx2_attn_d128_10, 128, true, false)
LTX2_ATTN_KERNEL(ltx2_attn_d128_11, 128, true, true)
LTX2_ATTN_KERNEL(ltx2_attn_d64_00, 64, false, false)
LTX2_ATTN_KERNEL(ltx2_attn_d64_01, 64, false, true)
LTX2_ATTN_KERNEL(ltx2_attn_d64_10, 64, true, false)
LTX2_ATTN_KERNEL(ltx2_attn_d64_11, 64, true, true)
