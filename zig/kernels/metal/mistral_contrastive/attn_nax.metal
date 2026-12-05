// Mistral-Contrastive NAX MHA self-attention (head_dim 128, causal text and bidirectional vision/temporal).
#include "../nax.h"
using namespace tfp;

// Defines supplied at load/contract compile time: MC_ATTN_NAME, MC_NQ, MC_CAUSAL (1 or 0), MC_DH (128), MC_SCALE.
constant constexpr int LD = MC_NQ * MC_DH;
constant constexpr float kMasked = -3.402823466e+38f;
constant constexpr float kLog2e = 1.44269504089f;

template <bool MAX>
inline void mc_fold(thread const frag<float>& f, thread float* r) {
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

constant constexpr int RT = 32;
constant constexpr int NS = MC_DH / 64;
constant constexpr int KS = 32;
constant constexpr int BKT = KS * NS;
constant constexpr int PH = BKT < 128 ? BKT : 128;
constant constexpr int PP = PH + 8;

inline frag<bfloat> mc_q_blk(const device bfloat* p, int ld, int r, int c, short2 home, int nr) {
  if (nr == 32) {
#ifndef TF_SIMD_FRAGS
    const device bfloat* q = p + (r + home.y) * ld + c + home.x;
    return frag<bfloat>(*(const device bfloat4*)q, *(const device bfloat4*)(q + 8 * ld));
#else
    frag<bfloat> f;
    frag_get(f, p, ld, r, c, home);
    return f;
#endif
  }
  frag<bfloat> f;
  frag_get_in(f, p, ld, r, c, home, nr, MC_DH);
  return f;
}

inline frag<bfloat> mc_k_blk(const device bfloat* p, int ld, int r, int c, short2 home, int valid) {
  if (valid == 32) {
#ifndef TF_SIMD_FRAGS
    const device bfloat* q = p + (r + home.y) * ld + c + home.x;
    return frag<bfloat>(*(const device bfloat4*)q, *(const device bfloat4*)(q + 8 * ld));
#else
    frag<bfloat> f;
    frag_get_t(f, p, ld, r, c, home);
    return f;
#endif
  }
  frag<bfloat> f = frag<bfloat>(0);
  if (r == 0 && valid > 0) frag_get_t_in(f, p, ld, 0, c, home, min(16, valid), MC_DH);
  if (r == 16 && valid > 16) frag_get_t_in(f, p, ld, 16, c, home, valid, MC_DH);
  return f;
}

inline frag<float> mc_prob_frag(const threadgroup float* pt, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  const threadgroup float* q = pt + (r + home.y) * PP + c + home.x;
  return frag<float>(*(const threadgroup vec<float, 4>*)q, *(const threadgroup vec<float, 4>*)(q + 8 * PP));
#else
  frag<float> f;
  frag_get(f, pt, PP, r, c, home);
  return f;
#endif
}

inline void mc_prob_put(threadgroup float* pt, int r, int c, short2 home, thread const frag<float>& s) {
#ifndef TF_SIMD_FRAGS
  threadgroup float* q = pt + (r + home.y) * PP + c + home.x;
  *(threadgroup vec<float, 4>*)q = vec<float, 4>(s[0], s[1], s[2], s[3]);
  *(threadgroup vec<float, 4>*)(q + 8 * PP) = vec<float, 4>(s[4], s[5], s[6], s[7]);
#else
  TF_UNROLL
  for (short e = 0; e < 8; e++) pt[(r + home.y + (e >> 2) * 8) * PP + c + home.x + TF_COL(e)] = s[e];
#endif
}

[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void MC_ATTN_NAME(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                             const device bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],
                             constant int& R [[buffer(4)]], uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  if (R <= 0) return;
  const int h_idx = int(tg.y);
  const int r0 = int(tg.x) * RT;
  const int q_rows = min(RT, R - r0);
  if (q_rows <= 0) return;
  const long b_off = long(tg.z) * long(R) * LD;
  const device bfloat* q = Q + b_off + long(r0) * LD + h_idx * MC_DH;
  const device bfloat* kc = K + b_off + h_idx * MC_DH;
  const device bfloat* vc = V + b_off + h_idx * MC_DH + int(sg) * 64;
  const short2 home = frag_home(ushort(lane));
  threadgroup float pt[RT * PP];
  threadgroup float rowmax[NS][RT];
  frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = frag<float>(0);
  float top[4] = {kMasked, kMasked, kMasked, kMasked}, total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const int last_q = r0 + q_rows - 1;
  const int v_limit = MC_CAUSAL ? min(R, last_q + 1) : R;
  const int kb_hi = (v_limit - 1) / BKT;
  for (int kb = 0; kb <= kb_hi; kb++) {
    const int kpos = kb * BKT + int(sg) * KS;
    const int k_valid = max(0, min(KS, R - kpos));
    const device bfloat* kblk = kc + long(min(kpos, max(0, R - 1))) * LD;
    frag<float> s[4];
    TF_UNROLL
    for (short i = 0; i < 4; i++) s[i] = frag<float>(0);
    for (int d = 0; d < MC_DH / 16; d++) {
      const frag<bfloat> k0 = mc_k_blk(kblk, LD, 0, 16 * d, home, k_valid);
      const frag<bfloat> k1 = mc_k_blk(kblk, LD, 16, 16 * d, home, k_valid);
      TF_UNROLL
      for (short h = 0; h < 2; h++) {
        const frag<bfloat> qf = mc_q_blk(q, LD, 16 * h, 16 * d, home, q_rows);
        mma_16x32<false, true>(s[2 * h], s[2 * h + 1], qf, k0, k1);
      }
    }
    TF_UNROLL
    for (short i = 0; i < 4; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        const int row = r0 + 16 * (i >> 1) + home.y + (e >> 2) * 8;
        const int col = kpos + 16 * (i & 1) + home.x + TF_COL(e);
        const bool out = (row >= R) || (col >= R) || (MC_CAUSAL && (col > row));
        s[i][e] = out ? kMasked : s[i][e] * (MC_SCALE * kLog2e);
      }
    }
    float top_new[4] = {top[0], top[1], top[2], top[3]};
    TF_UNROLL
    for (short i = 0; i < 4; i++) mc_fold<true>(s[i], top_new + 2 * (i >> 1));
    if (home.x == 0) {
      TF_UNROLL
      for (short j = 0; j < 4; j++) rowmax[sg][home.y + 8 * j] = top_new[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      for (int u = 0; u < NS; u++) top_new[j] = max(top_new[j], rowmax[u][home.y + 8 * j]);
    }
    TF_UNROLL
    for (short i = 0; i < 4; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) {
        s[i][e] = s[i][e] == kMasked ? 0.0f : fast::exp2(s[i][e] - top_new[2 * (i >> 1) + (e >> 2)]);
      }
    }
    float keep[4];
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      keep[j] = top[j] == kMasked ? 0.0f : fast::exp2(top[j] - top_new[j]);
      top[j] = top_new[j];
      total[j] = total[j] * keep[j];
    }
    TF_UNROLL
    for (short i = 0; i < 4; i++) mc_fold<false>(s[i], total + 2 * (i >> 1));
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * keep[2 * (i >> 2) + (e >> 2)];
    }
    for (int ph = 0; ph < BKT / PH; ph++) {
      if (ph > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (int(sg) / (PH / KS) == ph) {
        TF_UNROLL
        for (short i = 0; i < 4; i++) mc_prob_put(pt, 16 * (i >> 1), int(sg) * KS - ph * PH + 16 * (i & 1), home, s[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int kk = 0; kk < PH / 16; kk++) {
        const int kp = kb * BKT + ph * PH + 16 * kk;
        if (kp >= v_limit) break;
        const int valid = min(16, v_limit - kp);
        const device bfloat* vblk = vc + long(kp) * LD;
        frag<bfloat> v0, v1;
        TF_UNROLL
        for (short d = 0; d < 4; d += 2) {
          if (valid == 16) {
            frag_get(v0, vblk, LD, 0, 16 * d, home);
            frag_get(v1, vblk, LD, 0, 16 * d + 16, home);
          } else {
            frag_get_in(v0, vblk, LD, 0, 16 * d, home, valid, MC_DH);
            frag_get_in(v1, vblk, LD, 0, 16 * d + 16, home, valid, MC_DH);
          }
          TF_UNROLL
          for (short h = 0; h < 2; h++) {
            const frag<float> pf = mc_prob_frag(pt, 16 * h, 16 * kk, home);
            mma_16x32<false, false>(acc[4 * h + d], acc[4 * h + d + 1], pf, v0, v1);
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (home.x == 0) {
    TF_UNROLL
    for (short j = 0; j < 4; j++) rowmax[sg][home.y + 8 * j] = total[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv[4];
  TF_UNROLL
  for (short j = 0; j < 4; j++) {
    float t = 0.0f;
    for (int u = 0; u < NS; u++) t += rowmax[u][home.y + 8 * j];
    inv[j] = 1.0f / t;
  }
  device bfloat* o = O + b_off + long(r0) * LD + h_idx * MC_DH + int(sg) * 64;
  TF_UNROLL
  for (short i = 0; i < 8; i++) {
    TF_UNROLL
    for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * inv[2 * (i >> 2) + (e >> 2)];
    frag_put_in(acc[i], o, LD, 16 * (i >> 2), 16 * (i & 3), home, q_rows, 64);
  }
}
