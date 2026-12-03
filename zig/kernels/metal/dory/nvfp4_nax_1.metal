[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_m16(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  dory_nvfp4_m16_tile(X, W, S, Y, a.rows, a.n, a.k, a.ldy, a.global, 32u * tg.x, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_pf(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4Args& a [[buffer(3)]],
    device bfloat* Y [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_w[32 * 72];
  dory_nvfp4_r64_tile(X, W, S, Y, a.rows, a.n, a.k, a.ldy, a.global, 32u * tg.x, 64u * tg.y, sg, lane, tg_w);
}

#define DORY_FP4_PAIR_SELECT()                                                               \
  const uint col = 32u * tg.x;                                                               \
  if (col >= a.n0 + a.n1) return;                                                            \
  const bool is0 = col < a.n0;                                                               \
  const device ushort* W = is0 ? W0 : W1;                                                    \
  const device uchar* S = is0 ? S0 : S1;                                                     \
  device bfloat* Y = is0 ? Y0 : Y1;                                                          \
  const uint n_out = is0 ? a.n0 : a.n1;                                                      \
  const uint ldy = is0 ? a.ldy0 : a.ldy1;                                                    \
  const float g_out = is0 ? a.g0 : a.g1;                                                     \
  const uint w0 = is0 ? col : (col - a.n0)

#define DORY_FP4_PAIR_SMALL(NAME, MAX_M, NP)                                                 \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device bfloat* X [[buffer(0)]],                                                  \
      const device ushort* W0 [[buffer(1)]],                                                 \
      const device uchar* S0 [[buffer(2)]],                                                  \
      const device ushort* W1 [[buffer(3)]],                                                 \
      const device uchar* S1 [[buffer(4)]],                                                  \
      device bfloat* Y0 [[buffer(5)]],                                                       \
      device bfloat* Y1 [[buffer(6)]],                                                       \
      constant DoryFp4PairArgs& a [[buffer(7)]],                                             \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    DORY_FP4_PAIR_SELECT();                                                                  \
    dory_nvfp4_small_tile<MAX_M>(X, W, S, Y, a.rows, n_out, a.k, ldy, g_out, w0, sg, lane, part); \
  }

DORY_FP4_PAIR_SMALL(tf_dory_nvfp4_pair_m1, 1u, 256)
DORY_FP4_PAIR_SMALL(tf_dory_nvfp4_pair_m2, 2u, 512)
DORY_FP4_PAIR_SMALL(tf_dory_nvfp4_pair_m4, 4u, 1024)
DORY_FP4_PAIR_SMALL(tf_dory_nvfp4_pair_m8, 8u, 2048)

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_pair_m16(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device ushort* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  DORY_FP4_PAIR_SELECT();
  dory_nvfp4_m16_tile(X, W, S, Y, a.rows, n_out, a.k, ldy, g_out, w0, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_pair_pf(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W0 [[buffer(1)]],
    const device uchar* S0 [[buffer(2)]],
    const device ushort* W1 [[buffer(3)]],
    const device uchar* S1 [[buffer(4)]],
    device bfloat* Y0 [[buffer(5)]],
    device bfloat* Y1 [[buffer(6)]],
    constant DoryFp4PairArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_w[32 * 72];
  DORY_FP4_PAIR_SELECT();
  dory_nvfp4_r64_tile(X, W, S, Y, a.rows, n_out, a.k, ldy, g_out, w0, 64u * tg.y, sg, lane, tg_w);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_nvfp4_qkv_m16(
    const device bfloat* X [[buffer(0)]],
    const device ushort* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device ushort* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device ushort* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  const uint col = 32u * tg.x;
  const uint b1 = a.nq;
  const uint b2 = b1 + a.nk;
  if (col >= b2 + a.nv) return;
  const device ushort* W;
  const device uchar* S;
  device bfloat* Y;
  uint n_out, ldy, w0;
  float g_out;
  if (col < b1)      { W = Wq; S = Sq; Y = Yq; n_out = a.nq; ldy = a.ldyq; g_out = a.gq; w0 = col; }
  else if (col < b2) { W = Wk; S = Sk; Y = Yk; n_out = a.nk; ldy = a.ldyk; g_out = a.gk; w0 = col - b1; }
  else               { W = Wv; S = Sv; Y = Yv; n_out = a.nv; ldy = a.ldyv; g_out = a.gv; w0 = col - b2; }
  dory_nvfp4_m16_tile(X, W, S, Y, a.rows, n_out, a.k, ldy, g_out, w0, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_qkv_pf(
    const device bfloat* X [[buffer(0)]],
    const device ushort* Wq [[buffer(1)]],
    const device uchar* Sq [[buffer(2)]],
    const device ushort* Wk [[buffer(3)]],
    const device uchar* Sk [[buffer(4)]],
    const device ushort* Wv [[buffer(5)]],
    const device uchar* Sv [[buffer(6)]],
    device bfloat* Yq [[buffer(7)]],
    device bfloat* Yk [[buffer(8)]],
    device bfloat* Yv [[buffer(9)]],
    constant DoryFp4QkvArgs& a [[buffer(10)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_w[32 * 72];
  const uint col = 32u * tg.x;
  const uint b1 = a.nq;
  const uint b2 = b1 + a.nk;
  if (col >= b2 + a.nv) return;
  const device ushort* W;
  const device uchar* S;
  device bfloat* Y;
  uint n_out, ldy, w0;
  float g_out;
  if (col < b1)      { W = Wq; S = Sq; Y = Yq; n_out = a.nq; ldy = a.ldyq; g_out = a.gq; w0 = col; }
  else if (col < b2) { W = Wk; S = Sk; Y = Yk; n_out = a.nk; ldy = a.ldyk; g_out = a.gk; w0 = col - b1; }
  else               { W = Wv; S = Sv; Y = Yv; n_out = a.nv; ldy = a.ldyv; g_out = a.gv; w0 = col - b2; }
  dory_nvfp4_r64_tile(X, W, S, Y, a.rows, n_out, a.k, ldy, g_out, w0, 64u * tg.y, sg, lane, tg_w);
}

#undef DORY_FP4_DECODE4_H
#undef DORY_FP4_SINGLE_SMALL
#undef DORY_FP4_PAIR_SELECT
#undef DORY_FP4_PAIR_SMALL

struct DoryDfBlkDescNax {
  ulong k_ptr;
  ulong v_ptr;
  uint anchor;
  uint hi;
  uint floor_k;
  uint first;
  uint blocks;
  uint row_base;
};

struct DoryDfVecBatchArgsNax {
  uint rows, heads, groups, ring;
  uint chunk, max_blocks, n_blocks, row_stride;
  float scale;
  uint pad;
};

template <bool MAX>
inline void dory_df_pa_fold(thread const tfp::frag<float>& f, thread float* r) {
  TF_UNROLL
  for (short h = 0; h < 2; ++h) {
    const short b = 4 * h;
    float t = MAX ? max(max(f[b], f[b + 1]), max(f[b + 2], f[b + 3]))
                  : (f[b] + f[b + 1]) + (f[b + 2] + f[b + 3]);
    const float u = simd_shuffle_xor(t, ushort(1));
    t = MAX ? max(t, u) : t + u;
    const float w = simd_shuffle_xor(t, ushort(8));
    t = MAX ? max(t, w) : t + w;
    r[h] = MAX ? max(r[h], t) : r[h] + t;
  }
}

// Batched non-causal GQA-4 (NQ=16, KVH=4, DH=256) NAX drafter Split-KV attention
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_df_attn_nax_split(
    const device bfloat* Q [[buffer(0)]],
    constant DoryDfVecBatchArgsNax& a [[buffer(1)]],
    constant DoryDfBlkDescNax* descs [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device bfloat* O [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NQ = 16;
  constexpr int G = 4;
  constexpr int DH = 256;
  constexpr int LD = 4 * DH;
  constexpr int PP = 72;
  constexpr float kMasked = -3.402823466e+38f;
  constexpr float kLog2e = 1.44269504089f;

  const uint b_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - b_idx * a.max_blocks;
  if (b_idx >= a.n_blocks) return;
  const DoryDfBlkDescNax desc = descs[b_idx];
  if (blk_z >= desc.blocks) return;
  const uint r0_tok = tg.x * 8u;
  if (r0_tok >= a.rows) return;
  const uint kv = tg.y;
  if (kv >= 4u) return;

  const uint block = desc.first + blk_z;
  const uint from = max(desc.floor_k, block * a.chunk);
  const uint to = min(desc.hi, (block + 1u) * a.chunk);

  const uint mg = sg >> 1u; // 0: Q rows 0..15 (toks 0..3), 1: Q rows 16..31 (toks 4..7)
  const uint kg = sg & 1u;  // 0: K cols 0..31 & V dims 0..127, 1: K cols 32..63 & V dims 128..255
  const short2 home = tfp::frag_home(ushort(lane));

  const int m0 = int(16u * mg) + int(home.y);
  const int m1 = m0 + 8;
  const uint t0 = r0_tok + uint(m0 / G);
  const uint t1 = r0_tok + uint(m1 / G);
  const uint h0 = kv * uint(G) + uint(m0 % G);
  const uint h1 = kv * uint(G) + uint(m1 % G);
  const bool q_live0 = (t0 < a.rows);
  const bool q_live1 = (t1 < a.rows);

  if (from >= to) {
    if (kg == 0u && home.x == 0) {
      if (q_live0) {
        const size_t sl = ((size_t)h0 * a.row_stride + (desc.row_base + t0)) * a.max_blocks + blk_z;
        PM[sl] = kMasked;
        PL[sl] = 0.0f;
      }
      if (q_live1) {
        const size_t sl = ((size_t)h1 * a.row_stride + (desc.row_base + t1)) * a.max_blocks + blk_z;
        PM[sl] = kMasked;
        PL[sl] = 0.0f;
      }
    }
    return;
  }

  const device bfloat* qp0 = q_live0 ? (Q + ((size_t)(desc.row_base + t0) * NQ + h0) * DH + home.x) : Q;
  const device bfloat* qp1 = q_live1 ? (Q + ((size_t)(desc.row_base + t1) * NQ + h1) * DH + home.x) : Q;
  const device bfloat* kc = (const device bfloat*)desc.k_ptr + kv * DH;
  const device bfloat* vc = (const device bfloat*)desc.v_ptr + kv * DH + kg * 128u;

  threadgroup bfloat pt[2][16 * PP];    // 4,608 B
  threadgroup float rowmax[2][2][16];   //   256 B (total 4,864 B <= 8,192 B)

  tfp::frag<float> acc[8];
  TF_UNROLL
  for (short i = 0; i < 8; ++i) acc[i] = tfp::frag<float>(0.0f);
  float top[2] = {kMasked, kMasked};
  float total[2] = {0.0f, 0.0f};

  const float scale_log2e = a.scale * kLog2e;
  const uint k_start = (from / 64u) * 64u;
  const bool both_q_live = q_live0 && q_live1;

  for (uint k_tile = k_start; k_tile < to; k_tile += 64u) {
    const uint slot_tile = a.ring ? (k_tile % a.ring) : k_tile;
    const bool interior = (k_tile >= from) && (k_tile + 64u <= to);
    const bool k_direct = interior || (a.ring != 0u);
    const uint kpos = k_tile + kg * 32u;
    const uint kslot = slot_tile + kg * 32u;
    const device bfloat* kblk = kc + ulong(kslot) * LD;

    tfp::frag<float> s0(0.0f), s1(0.0f);
    if (k_direct) {
      for (int d = 0; d < DH / 16; ++d) {
        const int dc = 16 * d;
        const device bfloat* kp0 = kblk + int(home.y) * LD + dc + int(home.x);
        const tfp::frag<bfloat> fk0(*(const device bfloat4*)kp0, *(const device bfloat4*)(kp0 + 8 * LD));
        const device bfloat* kp1 = kp0 + 16 * LD;
        const tfp::frag<bfloat> fk1(*(const device bfloat4*)kp1, *(const device bfloat4*)(kp1 + 8 * LD));
        const tfp::frag<bfloat> qf = both_q_live
            ? tfp::frag<bfloat>(*(const device bfloat4*)(qp0 + dc), *(const device bfloat4*)(qp1 + dc))
            : tfp::frag<bfloat>(q_live0 ? *(const device bfloat4*)(qp0 + dc) : bfloat4(bfloat(0.0f)),
                                q_live1 ? *(const device bfloat4*)(qp1 + dc) : bfloat4(bfloat(0.0f)));
        tfp::mma_16x32<false, true>(s0, s1, qf, fk0, fk1);
      }
    } else {
      const int vk0 = (kpos < to) ? int(min(16u, to - kpos)) : 0;
      const int vk1 = (kpos + 16u < to) ? int(min(16u, to - (kpos + 16u))) : 0;
      for (int d = 0; d < DH / 16; ++d) {
        const int dc = 16 * d;
        tfp::frag<bfloat> fk0, fk1;
        tfp::frag_get_in(fk0, kblk, LD, 0, dc, home, vk0, DH);
        tfp::frag_get_in(fk1, kblk + 16 * LD, LD, 0, dc, home, vk1, DH);
        const tfp::frag<bfloat> qf = both_q_live
            ? tfp::frag<bfloat>(*(const device bfloat4*)(qp0 + dc), *(const device bfloat4*)(qp1 + dc))
            : tfp::frag<bfloat>(q_live0 ? *(const device bfloat4*)(qp0 + dc) : bfloat4(bfloat(0.0f)),
                                q_live1 ? *(const device bfloat4*)(qp1 + dc) : bfloat4(bfloat(0.0f)));
        tfp::mma_16x32<false, true>(s0, s1, qf, fk0, fk1);
      }
    }

    if (interior) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        s0[e] = s0[e] * scale_log2e;
        s1[e] = s1[e] * scale_log2e;
      }
    } else {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        const uint col0 = kpos + uint(home.x) + uint(e & 3);
        const uint col1 = col0 + 16u;
        s0[e] = (col0 < from || col0 >= to) ? kMasked : s0[e] * scale_log2e;
        s1[e] = (col1 < from || col1 >= to) ? kMasked : s1[e] * scale_log2e;
      }
    }

    float top_new[2] = {top[0], top[1]};
    dory_df_pa_fold<true>(s0, top_new);
    dory_df_pa_fold<true>(s1, top_new);
    if (home.x == 0) {
      rowmax[mg][kg][home.y] = top_new[0];
      rowmax[mg][kg][home.y + 8] = top_new[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top_new[0] = max(rowmax[mg][0][home.y], rowmax[mg][1][home.y]);
    top_new[1] = max(rowmax[mg][0][home.y + 8], rowmax[mg][1][home.y + 8]);

    TF_UNROLL
    for (short e = 0; e < 8; ++e) {
      const float tn = top_new[e >> 2];
      s0[e] = float(bfloat(s0[e] == kMasked ? 0.0f : fast::exp2(s0[e] - tn)));
      s1[e] = float(bfloat(s1[e] == kMasked ? 0.0f : fast::exp2(s1[e] - tn)));
    }
    const float keep0 = (top[0] == kMasked) ? 0.0f : fast::exp2(top[0] - top_new[0]);
    const float keep1 = (top[1] == kMasked) ? 0.0f : fast::exp2(top[1] - top_new[1]);
    top[0] = top_new[0];
    top[1] = top_new[1];
    total[0] = total[0] * keep0;
    total[1] = total[1] * keep1;
    dory_df_pa_fold<false>(s0, total);
    dory_df_pa_fold<false>(s1, total);

    TF_UNROLL
    for (short i = 0; i < 8; ++i) {
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        acc[i][e] = acc[i][e] * keep0;
        acc[i][4 + e] = acc[i][4 + e] * keep1;
      }
    }

    // Store probabilities into pt[mg][16 * PP]
    {
      threadgroup bfloat* pq0 = pt[mg] + int(home.y) * PP + int(kg * 32u) + int(home.x);
      *(threadgroup bfloat4*)pq0 = bfloat4(bfloat(s0[0]), bfloat(s0[1]), bfloat(s0[2]), bfloat(s0[3]));
      *(threadgroup bfloat4*)(pq0 + 8 * PP) = bfloat4(bfloat(s0[4]), bfloat(s0[5]), bfloat(s0[6]), bfloat(s0[7]));
      threadgroup bfloat* pq1 = pq0 + 16;
      *(threadgroup bfloat4*)pq1 = bfloat4(bfloat(s1[0]), bfloat(s1[1]), bfloat(s1[2]), bfloat(s1[3]));
      *(threadgroup bfloat4*)(pq1 + 8 * PP) = bfloat4(bfloat(s1[4]), bfloat(s1[5]), bfloat(s1[6]), bfloat(s1[7]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kk = 0; kk < 4; ++kk) {
      const uint kp = k_tile + uint(16 * kk);
      if (kp >= to) break;
      const uint vslot = slot_tile + uint(16 * kk);
      const device bfloat* vblk = vc + ulong(vslot) * LD;
      tfp::frag<bfloat> pf;
      tfp::frag_get_tg(pf, pt[mg], PP, 0, 16 * kk, home);
      const bool v_direct = k_direct || (kp + 16u <= to);
      const int valid_v = v_direct ? 16 : int(to - kp);
      TF_UNROLL
      for (short d = 0; d < 8; d += 2) {
        tfp::frag<bfloat> v0, v1;
        if (v_direct) {
          const device bfloat* vp0 = vblk + int(home.y) * LD + 16 * d + int(home.x);
          v0 = tfp::frag<bfloat>(*(const device bfloat4*)vp0, *(const device bfloat4*)(vp0 + 8 * LD));
          const device bfloat* vp1 = vp0 + 16;
          v1 = tfp::frag<bfloat>(*(const device bfloat4*)vp1, *(const device bfloat4*)(vp1 + 8 * LD));
        } else {
          tfp::frag_get_in(v0, vblk, LD, 0, 16 * d, home, valid_v, 128);
          tfp::frag_get_in(v1, vblk, LD, 0, 16 * d + 16, home, valid_v, 128);
        }
        tfp::mma_16x32<false, false>(acc[d], acc[d + 1], pf, v0, v1);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (home.x == 0) {
    rowmax[mg][kg][home.y] = total[0];
    rowmax[mg][kg][home.y + 8] = total[1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float l0 = rowmax[mg][0][home.y] + rowmax[mg][1][home.y];
  const float l1 = rowmax[mg][0][home.y + 8] + rowmax[mg][1][home.y + 8];

  if (desc.blocks == 1u) {
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    device bfloat* o0 = q_live0 ? (O + ((size_t)(desc.row_base + t0) * NQ + h0) * DH + kg * 128u + home.x) : nullptr;
    device bfloat* o1 = q_live1 ? (O + ((size_t)(desc.row_base + t1) * NQ + h1) * DH + kg * 128u + home.x) : nullptr;
    TF_UNROLL
    for (short d = 0; d < 8; ++d) {
      const tfp::frag<float> f = acc[d];
      if (o0 != nullptr) *(device bfloat4*)(o0 + 16 * d) = bfloat4(bfloat(f[0] * inv0), bfloat(f[1] * inv0), bfloat(f[2] * inv0), bfloat(f[3] * inv0));
      if (o1 != nullptr) *(device bfloat4*)(o1 + 16 * d) = bfloat4(bfloat(f[4] * inv1), bfloat(f[5] * inv1), bfloat(f[6] * inv1), bfloat(f[7] * inv1));
    }
    return;
  }

  const size_t sl0 = ((size_t)h0 * a.row_stride + (desc.row_base + t0)) * a.max_blocks + blk_z;
  const size_t sl1 = ((size_t)h1 * a.row_stride + (desc.row_base + t1)) * a.max_blocks + blk_z;
  if (kg == 0u && home.x == 0) {
    if (q_live0) { PM[sl0] = top[0]; PL[sl0] = l0; }
    if (q_live1) { PM[sl1] = top[1]; PL[sl1] = l1; }
  }
  device float* po0 = q_live0 ? (PO + sl0 * DH + kg * 128u + home.x) : nullptr;
  device float* po1 = q_live1 ? (PO + sl1 * DH + kg * 128u + home.x) : nullptr;
  TF_UNROLL
  for (short d = 0; d < 8; ++d) {
    const tfp::frag<float> f = acc[d];
    if (po0 != nullptr) *(device float4*)(po0 + 16 * d) = float4(f[0], f[1], f[2], f[3]);
    if (po1 != nullptr) *(device float4*)(po1 + 16 * d) = float4(f[4], f[5], f[6], f[7]);
  }
}
