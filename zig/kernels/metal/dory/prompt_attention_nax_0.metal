// Dory 1.0 GQA-packed prompt attention on M5 tensor units: 2x-M (NM=2, 8 SGs = 256 thr, 2*(32/G) tokens x G quer...
#include "../nax.h"
using namespace tfp;

// Defines: TF_PROMPT_ATTENTION (name), DH, NQ, G (query heads per KV head, divides 32), KVH, WINDOW (0: full), R...

constant constexpr int LD = KVH * DH;
constant constexpr float kMasked = -3.402823466e+38f;
constant constexpr float kLog2e = 1.44269504089f;

template <bool MAX>
inline void dory_pa_fold(thread const frag<float>& f, thread float* r) {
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

constant constexpr int NM = 2;
constant constexpr int RT = 32;
constant constexpr int TOK_TILE = RT / G;
constant constexpr int NS = DH / 64;
constant constexpr int KS = 32;
constant constexpr int BKT = KS * NS;
constant constexpr int PH = BKT < 128 ? BKT : 128;
constant constexpr int PP = PH + 8;
using PT = bfloat;

inline frag<bfloat> dory_pa_kv_blk(const device bfloat* p, int ld, int r, int c, short2 home) {
  const device bfloat* q = p + (r + home.y) * ld + c + home.x;
  return frag<bfloat>(*(const device bfloat4*)q, *(const device bfloat4*)(q + 8 * ld));
}

inline frag<PT> dory_pa_prob_frag(const threadgroup PT* pt, int r, int c, short2 home) {
  const threadgroup PT* q = pt + (r + home.y) * PP + c + home.x;
  return frag<PT>(*(const threadgroup vec<PT, 4>*)q, *(const threadgroup vec<PT, 4>*)(q + 8 * PP));
}

inline void dory_pa_prob_put(threadgroup PT* pt, int r, int c, short2 home, thread const frag<float>& s) {
  threadgroup PT* q = pt + (r + home.y) * PP + c + home.x;
  *(threadgroup vec<PT, 4>*)q = vec<PT, 4>(PT(s[0]), PT(s[1]), PT(s[2]), PT(s[3]));
  *(threadgroup vec<PT, 4>*)(q + 8 * PP) = vec<PT, 4>(PT(s[4]), PT(s[5]), PT(s[6]), PT(s[7]));
}

// Q [R, NQ, DH] at positions p0..; K, V [slot, KVH, DH]; O [R, NQ, DH]. P: rows, p0.
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void TF_PROMPT_ATTENTION(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                                    const device bfloat* V [[buffer(2)]], device bfloat* O [[buffer(3)]],
                                    constant int2& P [[buffer(4)]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) {
  const int R = P.x, p0 = P.y;
  const int kv = int(tg.y);
  const int tg_tok0 = int(tg.x) * (NM * TOK_TILE);
  if (tg_tok0 >= R) return;
  const int tg_tok_rows = min(NM * TOK_TILE, R - tg_tok0);

  const int mg = int(sg) / NS;
  const int dg = int(sg) % NS;
  const int r0_tok = tg_tok0 + mg * TOK_TILE;
  const int tok_rows = max(0, min(TOK_TILE, R - r0_tok));

  const device bfloat* kc = K + kv * DH;
  const device bfloat* vc = V + kv * DH + dg * 64;
  const short2 home = frag_home(ushort(lane));

  // Precompute invariant Q row pointers for h=0,1 (upper & lower 8 rows) once outside kb/d loops.
  const device bfloat* q_ptr[4];
  bool q_live[4];
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int m0 = 16 * h + int(home.y);
    const int m1 = m0 + 8;
    const int t0 = r0_tok + m0 / G;
    const int t1 = r0_tok + m1 / G;
    q_live[2 * h] = (t0 < R);
    q_live[2 * h + 1] = (t1 < R);
    q_ptr[2 * h] = q_live[2 * h] ? (Q + (long(t0) * NQ + kv * G + (m0 % G)) * DH + home.x) : Q;
    q_ptr[2 * h + 1] = q_live[2 * h + 1] ? (Q + (long(t1) * NQ + kv * G + (m1 % G)) * DH + home.x) : Q;
  }

  threadgroup PT pt[NM][RT * PP];
  threadgroup float rowmax[NM][NS][RT];
  frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = frag<float>(0);
  float top[4] = {kMasked, kMasked, kMasked, kMasked}, total[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  const int first_pos = p0 + r0_tok;
  const int last_pos = first_pos + tok_rows - 1;
  const int lo = WINDOW ? max(0, p0 + tg_tok0 - WINDOW + 1) : 0;
  const int last_tg_pos = p0 + tg_tok0 + tg_tok_rows - 1;
  const float scale_log2e = SCALE * kLog2e;

  for (int kb = lo / BKT; kb <= last_tg_pos / BKT; kb++) {
    const int kpos = kb * BKT + dg * KS;
    const int slot = RING ? kpos % RING : kpos;
    const device bfloat* kblk = kc + long(slot) * LD;
    frag<float> s[4];
    TF_UNROLL
    for (short i = 0; i < 4; i++) s[i] = frag<float>(0);
    const bool all_q_live = (tok_rows == TOK_TILE);
    for (int d = 0; d < DH / 16; d++) {
      const int dc = 16 * d;
      const frag<bfloat> k0 = dory_pa_kv_blk(kblk, LD, 0, dc, home);
      const frag<bfloat> k1 = dory_pa_kv_blk(kblk, LD, 16, dc, home);
      if (all_q_live) {
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          const frag<bfloat> qf(*(const device bfloat4*)(q_ptr[2 * h] + dc),
                                *(const device bfloat4*)(q_ptr[2 * h + 1] + dc));
          mma_16x32<false, true>(s[2 * h], s[2 * h + 1], qf, k0, k1);
        }
      } else {
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          const bfloat4 v0 = q_live[2 * h] ? *(const device bfloat4*)(q_ptr[2 * h] + dc) : bfloat4(bfloat(0.0f));
          const bfloat4 v1 = q_live[2 * h + 1] ? *(const device bfloat4*)(q_ptr[2 * h + 1] + dc) : bfloat4(bfloat(0.0f));
          const frag<bfloat> qf(v0, v1);
          mma_16x32<false, true>(s[2 * h], s[2 * h + 1], qf, k0, k1);
        }
      }
    }
    const bool interior = all_q_live && ((kb + 1) * BKT - 1 <= first_pos) &&
                          (!WINDOW || (kb * BKT >= last_pos - WINDOW + 1));
    if (interior) {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) s[i][e] = s[i][e] * scale_log2e;
      }
    } else {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int local_m = 16 * (i >> 1) + int(home.y) + (e >> 2) * 8;
          const int tok_local = local_m / G;
          const int row = first_pos + tok_local;
          const int col = kpos + 16 * (i & 1) + int(home.x) + (e & 3);
          const bool out = (tok_local >= tok_rows) || (col > row) || (WINDOW && col < row - WINDOW + 1);
          s[i][e] = out ? kMasked : s[i][e] * scale_log2e;
        }
      }
    }
    float top_new[4] = {top[0], top[1], top[2], top[3]};
    TF_UNROLL
    for (short i = 0; i < 4; i++) dory_pa_fold<true>(s[i], top_new + 2 * (i >> 1));
    if (home.x == 0) {
      TF_UNROLL
      for (short j = 0; j < 4; j++) rowmax[mg][dg][home.y + 8 * j] = top_new[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      for (int t = 0; t < NS; t++) top_new[j] = max(top_new[j], rowmax[mg][t][home.y + 8 * j]);
    }
    if (interior) {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const float p_raw = fast::exp2(s[i][e] - top_new[2 * (i >> 1) + (e >> 2)]);
          s[i][e] = float(PT(p_raw));
        }
      }
    } else {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          // Round probabilities to bfloat before summing denominator so total matches PT=bfloat V-matmul (zero l...
          const float p_raw = s[i][e] == kMasked ? 0.0f : fast::exp2(s[i][e] - top_new[2 * (i >> 1) + (e >> 2)]);
          s[i][e] = float(PT(p_raw));
        }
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
    for (short i = 0; i < 4; i++) dory_pa_fold<false>(s[i], total + 2 * (i >> 1));
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * keep[2 * (i >> 2) + (e >> 2)];
    }
    const bool full_v_blk = ((kb + 1) * BKT - 1 <= last_tg_pos);
    for (int ph = 0; ph < BKT / PH; ph++) {
      if (ph > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (dg / (PH / KS) == ph) {
        TF_UNROLL
        for (short i = 0; i < 4; i++) dory_pa_prob_put(pt[mg], 16 * (i >> 1), dg * KS - ph * PH + 16 * (i & 1), home, s[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (full_v_blk) {
        for (int kk = 0; kk < PH / 16; kk++) {
          const int kp = kb * BKT + ph * PH + 16 * kk;
          const device bfloat* vblk = vc + long(RING ? kp % RING : kp) * LD;
          TF_UNROLL
          for (short d = 0; d < 4; d += 2) {
            const frag<bfloat> v0 = dory_pa_kv_blk(vblk, LD, 0, 16 * d, home);
            const frag<bfloat> v1 = dory_pa_kv_blk(vblk, LD, 0, 16 * d + 16, home);
            TF_UNROLL
            for (short h = 0; h < 2; h++) {
              const frag<PT> pf = dory_pa_prob_frag(pt[mg], 16 * h, 16 * kk, home);
              mma_16x32<false, false>(acc[4 * h + d], acc[4 * h + d + 1], pf, v0, v1);
            }
          }
        }
      } else {
        for (int kk = 0; kk < PH / 16; kk++) {
          const int kp = kb * BKT + ph * PH + 16 * kk;
          if (kp > last_tg_pos) break;
          const int valid = min(16, last_tg_pos + 1 - kp);
          const device bfloat* vblk = vc + long(RING ? kp % RING : kp) * LD;
          frag<bfloat> v0, v1;
          TF_UNROLL
          for (short d = 0; d < 4; d += 2) {
            if (valid == 16) {
              v0 = dory_pa_kv_blk(vblk, LD, 0, 16 * d, home);
              v1 = dory_pa_kv_blk(vblk, LD, 0, 16 * d + 16, home);
            } else {
              frag_get_in(v0, vblk, LD, 0, 16 * d, home, valid, DH);
              frag_get_in(v1, vblk, LD, 0, 16 * d + 16, home, valid, DH);
            }
            TF_UNROLL
            for (short h = 0; h < 2; h++) {
              const frag<PT> pf = dory_pa_prob_frag(pt[mg], 16 * h, 16 * kk, home);
              mma_16x32<false, false>(acc[4 * h + d], acc[4 * h + d + 1], pf, v0, v1);
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (home.x == 0) {
    TF_UNROLL
    for (short j = 0; j < 4; j++) rowmax[mg][dg][home.y + 8 * j] = total[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float inv[4];
  TF_UNROLL
  for (short j = 0; j < 4; j++) {
    float t = 0.0f;
    for (int u = 0; u < NS; u++) t += rowmax[mg][u][home.y + 8 * j];
    inv[j] = 1.0f / t;
  }
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int m0 = 16 * h + int(home.y);
    const int m1 = m0 + 8;
    const int t0 = m0 / G;
    const int t1 = m1 / G;
    const float inv0 = inv[2 * h];
    const float inv1 = inv[2 * h + 1];
    device bfloat* o0 = (t0 < tok_rows) ? (O + (long(r0_tok + t0) * NQ + kv * G + (m0 % G)) * DH + dg * 64 + home.x) : nullptr;
    device bfloat* o1 = (t1 < tok_rows) ? (O + (long(r0_tok + t1) * NQ + kv * G + (m1 % G)) * DH + dg * 64 + home.x) : nullptr;
    TF_UNROLL
    for (short d = 0; d < 4; d++) {
      const frag<float> f = acc[4 * h + d];
      if (o0 != nullptr) {
        *(device bfloat4*)(o0 + 16 * d) = bfloat4(bfloat(f[0] * inv0), bfloat(f[1] * inv0), bfloat(f[2] * inv0), bfloat(f[3] * inv0));
      }
      if (o1 != nullptr) {
        *(device bfloat4*)(o1 + 16 * d) = bfloat4(bfloat(f[4] * inv1), bfloat(f[5] * inv1), bfloat(f[6] * inv1), bfloat(f[7] * inv1));
      }
    }
  }
}

// Split-KV prompt attention (full and sliding ring) on fixed key blocks (kv_blocks * BKT keys per split), 2x-M...
[[max_total_threads_per_threadgroup(256)]]
[[kernel]] void dory_prompt_attention_split(const device bfloat* Q [[buffer(0)]], const device bfloat* K [[buffer(1)]],
                                            const device bfloat* V [[buffer(2)]], device float* pm [[buffer(3)]],
                                            device float* pl [[buffer(4)]], device float* po [[buffer(5)]],
                                            constant int4& P [[buffer(6)]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint lane [[thread_index_in_simdgroup]],
                                            uint3 tg [[threadgroup_position_in_grid]]) {
  const int R = P.x, p0 = P.y, n_splits = P.z, kv_blocks = P.w;
  const int kv = int(tg.y);
  const int split_id = int(tg.z);
  const int tg_tok0 = int(tg.x) * (NM * TOK_TILE);
  if (tg_tok0 >= R) return;
  const int tg_tok_rows = min(NM * TOK_TILE, R - tg_tok0);

  const int mg = int(sg) / NS;
  const int dg = int(sg) % NS;
  const int r0_tok = tg_tok0 + mg * TOK_TILE;
  const int tok_rows = max(0, min(TOK_TILE, R - r0_tok));

  const int first_pos = p0 + r0_tok;
  const int last_pos = first_pos + tok_rows - 1;
  const int lo = WINDOW ? max(0, p0 + tg_tok0 - WINDOW + 1) : 0;
  const int last_tg_pos = p0 + tg_tok0 + tg_tok_rows - 1;
  const int kb_begin = (lo / BKT) + split_id * kv_blocks;
  const int kb_end = min(kb_begin + kv_blocks, last_tg_pos / BKT + 1);
  const short2 home = frag_home(ushort(lane));

  if (kb_begin >= kb_end) {
    if (dg == 0 && home.x == 0) {
      TF_UNROLL
      for (short j = 0; j < 4; j++) {
        const int m = int(home.y) + 8 * int(j);
        const int t = m / G;
        if (t < tok_rows) {
          const long slot = (long(r0_tok + t) * NQ + kv * G + (m % G)) * n_splits + split_id;
          pm[slot] = kMasked;
          pl[slot] = 0.0f;
        }
      }
    }
    return;
  }

  const device bfloat* kc = K + kv * DH;
  const device bfloat* vc = V + kv * DH + dg * 64;
  const device bfloat* q_ptr[4];
  bool q_live[4];
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int m0 = 16 * h + int(home.y);
    const int m1 = m0 + 8;
    const int t0 = r0_tok + m0 / G;
    const int t1 = r0_tok + m1 / G;
    q_live[2 * h] = (t0 < R);
    q_live[2 * h + 1] = (t1 < R);
    q_ptr[2 * h] = q_live[2 * h] ? (Q + (long(t0) * NQ + kv * G + (m0 % G)) * DH + home.x) : Q;
    q_ptr[2 * h + 1] = q_live[2 * h + 1] ? (Q + (long(t1) * NQ + kv * G + (m1 % G)) * DH + home.x) : Q;
  }

  threadgroup PT pt[NM][RT * PP];
  threadgroup float rowmax[NM][NS][RT];
  frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; i++) acc[i] = frag<float>(0);
  float top[4] = {kMasked, kMasked, kMasked, kMasked}, total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const float scale_log2e = SCALE * kLog2e;
  const bool all_q_live = (tok_rows == TOK_TILE);

  for (int kb = kb_begin; kb < kb_end; kb++) {
    const int kpos = kb * BKT + dg * KS;
    const int slot = RING ? (kpos % RING) : kpos;
    const device bfloat* kblk = kc + long(slot) * LD;
    frag<float> s[4];
    TF_UNROLL
    for (short i = 0; i < 4; i++) s[i] = frag<float>(0);
    for (int d = 0; d < DH / 16; d++) {
      const int dc = 16 * d;
      const frag<bfloat> k0 = dory_pa_kv_blk(kblk, LD, 0, dc, home);
      const frag<bfloat> k1 = dory_pa_kv_blk(kblk, LD, 16, dc, home);
      if (all_q_live) {
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          const frag<bfloat> qf(*(const device bfloat4*)(q_ptr[2 * h] + dc),
                                *(const device bfloat4*)(q_ptr[2 * h + 1] + dc));
          mma_16x32<false, true>(s[2 * h], s[2 * h + 1], qf, k0, k1);
        }
      } else {
        TF_UNROLL
        for (short h = 0; h < 2; h++) {
          const bfloat4 v0 = q_live[2 * h] ? *(const device bfloat4*)(q_ptr[2 * h] + dc) : bfloat4(bfloat(0.0f));
          const bfloat4 v1 = q_live[2 * h + 1] ? *(const device bfloat4*)(q_ptr[2 * h + 1] + dc) : bfloat4(bfloat(0.0f));
          const frag<bfloat> qf(v0, v1);
          mma_16x32<false, true>(s[2 * h], s[2 * h + 1], qf, k0, k1);
        }
      }
    }
    const bool interior = all_q_live && ((kb + 1) * BKT - 1 <= first_pos) &&
                          (!WINDOW || (kb * BKT >= last_pos - WINDOW + 1));
    if (interior) {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) s[i][e] = s[i][e] * scale_log2e;
      }
    } else {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const int local_m = 16 * (i >> 1) + int(home.y) + (e >> 2) * 8;
          const int tok_local = local_m / G;
          const int row = first_pos + tok_local;
          const int col = kpos + 16 * (i & 1) + int(home.x) + (e & 3);
          const bool out = (tok_local >= tok_rows) || (col > row) || (WINDOW && col < row - WINDOW + 1);
          s[i][e] = out ? kMasked : s[i][e] * scale_log2e;
        }
      }
    }
    float top_new[4] = {top[0], top[1], top[2], top[3]};
    TF_UNROLL
    for (short i = 0; i < 4; i++) dory_pa_fold<true>(s[i], top_new + 2 * (i >> 1));
    if (home.x == 0) {
      TF_UNROLL
      for (short j = 0; j < 4; j++) rowmax[mg][dg][home.y + 8 * j] = top_new[j];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      for (int t = 0; t < NS; t++) top_new[j] = max(top_new[j], rowmax[mg][t][home.y + 8 * j]);
    }
    if (interior) {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const float p_raw = fast::exp2(s[i][e] - top_new[2 * (i >> 1) + (e >> 2)]);
          s[i][e] = float(PT(p_raw));
        }
      }
    } else {
      TF_UNROLL
      for (short i = 0; i < 4; i++) {
        TF_UNROLL
        for (short e = 0; e < 8; e++) {
          const float p_raw = s[i][e] == kMasked ? 0.0f : fast::exp2(s[i][e] - top_new[2 * (i >> 1) + (e >> 2)]);
          s[i][e] = float(PT(p_raw));
        }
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
    for (short i = 0; i < 4; i++) dory_pa_fold<false>(s[i], total + 2 * (i >> 1));
    TF_UNROLL
    for (short i = 0; i < 8; i++) {
      TF_UNROLL
      for (short e = 0; e < 8; e++) acc[i][e] = acc[i][e] * keep[2 * (i >> 2) + (e >> 2)];
    }
    const bool full_v_blk = ((kb + 1) * BKT - 1 <= last_tg_pos);
    for (int ph = 0; ph < BKT / PH; ph++) {
      if (ph > 0) threadgroup_barrier(mem_flags::mem_threadgroup);
      if (dg / (PH / KS) == ph) {
        TF_UNROLL
        for (short i = 0; i < 4; i++) dory_pa_prob_put(pt[mg], 16 * (i >> 1), dg * KS - ph * PH + 16 * (i & 1), home, s[i]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (full_v_blk) {
        for (int kk = 0; kk < PH / 16; kk++) {
          const int kp = kb * BKT + ph * PH + 16 * kk;
          const device bfloat* vblk = vc + long(RING ? (kp % RING) : kp) * LD;
          TF_UNROLL
          for (short d = 0; d < 4; d += 2) {
            const frag<bfloat> v0 = dory_pa_kv_blk(vblk, LD, 0, 16 * d, home);
            const frag<bfloat> v1 = dory_pa_kv_blk(vblk, LD, 0, 16 * d + 16, home);
            TF_UNROLL
            for (short h = 0; h < 2; h++) {
              const frag<PT> pf = dory_pa_prob_frag(pt[mg], 16 * h, 16 * kk, home);
              mma_16x32<false, false>(acc[4 * h + d], acc[4 * h + d + 1], pf, v0, v1);
            }
          }
        }
      } else {
        for (int kk = 0; kk < PH / 16; kk++) {
          const int kp = kb * BKT + ph * PH + 16 * kk;
          if (kp > last_tg_pos) break;
          const int valid = min(16, last_tg_pos + 1 - kp);
          const device bfloat* vblk = vc + long(RING ? (kp % RING) : kp) * LD;
          frag<bfloat> v0, v1;
          TF_UNROLL
          for (short d = 0; d < 4; d += 2) {
            if (valid == 16) {
              v0 = dory_pa_kv_blk(vblk, LD, 0, 16 * d, home);
              v1 = dory_pa_kv_blk(vblk, LD, 0, 16 * d + 16, home);
            } else {
              frag_get_in(v0, vblk, LD, 0, 16 * d, home, valid, DH);
              frag_get_in(v1, vblk, LD, 0, 16 * d + 16, home, valid, DH);
            }
            TF_UNROLL
            for (short h = 0; h < 2; h++) {
              const frag<PT> pf = dory_pa_prob_frag(pt[mg], 16 * h, 16 * kk, home);
              mma_16x32<false, false>(acc[4 * h + d], acc[4 * h + d + 1], pf, v0, v1);
            }
          }
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (home.x == 0) {
    TF_UNROLL
    for (short j = 0; j < 4; j++) rowmax[mg][dg][home.y + 8 * j] = total[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (dg == 0 && home.x == 0) {
    TF_UNROLL
    for (short j = 0; j < 4; j++) {
      const int m = int(home.y) + 8 * int(j);
      const int t = m / G;
      if (t < tok_rows) {
        float l_tot = 0.0f;
        for (int u = 0; u < NS; u++) l_tot += rowmax[mg][u][m];
        const long slot = (long(r0_tok + t) * NQ + kv * G + (m % G)) * n_splits + split_id;
        pm[slot] = top[j];
        pl[slot] = l_tot;
      }
    }
  }
  TF_UNROLL
  for (short h = 0; h < 2; h++) {
    const int m0 = 16 * h + int(home.y);
    const int m1 = m0 + 8;
    const int t0 = m0 / G;
    const int t1 = m1 / G;
    device float* o0 = (t0 < tok_rows)
        ? (po + ((long(r0_tok + t0) * NQ + kv * G + (m0 % G)) * n_splits + split_id) * DH + dg * 64 + home.x)
        : nullptr;
    device float* o1 = (t1 < tok_rows)
        ? (po + ((long(r0_tok + t1) * NQ + kv * G + (m1 % G)) * n_splits + split_id) * DH + dg * 64 + home.x)
        : nullptr;
    TF_UNROLL
    for (short d = 0; d < 4; d++) {
      const frag<float> f = acc[4 * h + d];
      if (o0 != nullptr) {
        *(device float4*)(o0 + 16 * d) = float4(f[0], f[1], f[2], f[3]);
      }
      if (o1 != nullptr) {
        *(device float4*)(o1 + 16 * d) = float4(f[4], f[5], f[6], f[7]);
      }
    }
  }
}
