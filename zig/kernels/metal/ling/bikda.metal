// LLaDA3.0 read-only BiKDA preview (tf_ling_bikda) and TVCE top-20 shortlist (tf_ling_llada3_shortlist).
#include <metal_stdlib>
using namespace metal;

constant constexpr uint BIKDA_D = 128u;
constant constexpr uint BIKDA_LEFT_TAPS = 4u;
constant constexpr uint BIKDA_RIGHT_TAPS = 3u;
constant constexpr uint BIKDA_MAX_T = 16u;

inline float bikda_sigmoid(float x) {
  const float e = precise::exp(-abs(x));
  return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

struct BikdaArgs {
  uint heads, head0, proj_stride, gate_stride, out_stride, log_rows;
  float lower_bound, eps;
};

struct BikdaSeg {
  uint first, rows, kept, flags, slot;
};

struct BikdaState {
  device const float* S;
  device const bfloat* conv;
  device const float* log_a;
  device const float* log_k;
  device const float* log_u;
  device const bfloat* log_x;
};

struct BikdaWeights {
  device const float* conv_q;
  device const float* conv_k;
  device const float* conv_v;
  device const float* conv_q_r;
  device const float* conv_k_r;
  device const float* conv_v_r;
  device const float* A_log;
  device const float* dt_bias;
  device const float* o_norm;
};

inline void bikda_update(thread float (&st)[16][4], thread const float* a, thread const float* kn,
                         thread const float* u) {
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 4; ++i) st[j][i] = fma(kn[i], u[j], st[j][i] * a[i]);
}

// Read-only BiKDA over T <= 16 preview rows: fwd from S + rev from 0 (before update), bf16 sum, gated RMSNorm.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_bikda(
    device const bfloat* proj [[buffer(0)]],
    device const bfloat* fgate [[buffer(1)]],
    device const bfloat* braw [[buffer(2)]],
    device const bfloat* g2 [[buffer(3)]],
    device bfloat* y [[buffer(4)]],
    device const BikdaSeg* segs [[buffer(5)]],
    constant BikdaState& base [[buffer(6)]],
    constant BikdaWeights& w [[buffer(7)]],
    constant BikdaArgs& a [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const BikdaSeg seg = segs[tg.y];
  if (seg.rows == 0u || seg.rows > BIKDA_MAX_T) return;

  threadgroup float o_fwd[BIKDA_MAX_T][BIKDA_D];
  threadgroup bfloat q_buf[BIKDA_MAX_T][BIKDA_D];
  threadgroup bfloat k_buf[BIKDA_MAX_T][BIKDA_D];
  threadgroup bfloat v_buf[BIKDA_MAX_T][BIKDA_D];
  threadgroup float a_buf[BIKDA_MAX_T][BIKDA_D];
  threadgroup float beta_buf[BIKDA_MAX_T];
  threadgroup float part[8];

  const uint hl = tg.x, h = a.head0 + hl, W = a.heads * BIKDA_D;
  const uint lr = a.log_rows, sz = a.heads * BIKDA_D;
  const BikdaState s = {
      base.S + ulong(seg.slot) * sz * BIKDA_D,
      base.conv + ulong(seg.slot) * 9u * W,
      base.log_a + ulong(seg.slot) * lr * sz,
      base.log_k + ulong(seg.slot) * lr * sz,
      base.log_u + ulong(seg.slot) * lr * sz,
      base.log_x + ulong(seg.slot) * lr * 3u * W,
  };
  device const float* S = s.S + ulong(hl) * BIKDA_D * BIKDA_D;

  float st[16][4];
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 4; ++i) st[j][i] = S[(16u * sg + uint(j)) * BIKDA_D + 4u * lane + uint(i)];

  uint ch[2];
  float cw_l[2][BIKDA_LEFT_TAPS], cw_r[2][BIKDA_RIGHT_TAPS], hist[2][3];
  const uint nch = t < 128u ? 2u : 1u;
  for (uint c = 0u; c < nch; ++c) {
    const uint lc = t + 256u * c, part3 = lc / BIKDA_D, d = lc % BIKDA_D;
    ch[c] = part3 * W + hl * BIKDA_D + d;
    device const float* cwl = (part3 == 0u ? w.conv_q : part3 == 1u ? w.conv_k : w.conv_v) +
                              ulong(h * BIKDA_D + d) * BIKDA_LEFT_TAPS;
    device const float* cwr = (part3 == 0u ? w.conv_q_r : part3 == 1u ? w.conv_k_r : w.conv_v_r) +
                              ulong(h * BIKDA_D + d) * BIKDA_RIGHT_TAPS;
    for (uint j = 0u; j < BIKDA_LEFT_TAPS; ++j) cw_l[c][j] = cwl[j];
    for (uint j = 0u; j < BIKDA_RIGHT_TAPS; ++j) cw_r[c][j] = cwr[j];
    for (uint j = 0u; j < 3u; ++j) hist[c][j] = float(s.conv[ulong(j) * 3u * W + ch[c]]);
  }

  // Replay kept rows from uncommitted verify window into registers (read-only).
  for (uint r = 0u; r < seg.kept; ++r) {
    float ka[4], kk[4], ku[16];
    for (int i = 0; i < 4; ++i) {
      ka[i] = s.log_a[(ulong(r) * a.heads + hl) * BIKDA_D + 4u * lane + uint(i)];
      kk[i] = s.log_k[(ulong(r) * a.heads + hl) * BIKDA_D + 4u * lane + uint(i)];
    }
    for (int j = 0; j < 16; ++j) ku[j] = s.log_u[(ulong(r) * a.heads + hl) * BIKDA_D + 16u * sg + uint(j)];
    bikda_update(st, ka, kk, ku);
    for (uint c = 0u; c < nch; ++c) {
      hist[c][0] = hist[c][1];
      hist[c][1] = hist[c][2];
      hist[c][2] = float(s.log_x[ulong(r) * 3u * W + ch[c]]);
    }
  }

  const float A = precise::exp(w.A_log[h]);

  // Pass 1: Forward scan (r = 0 .. seg.rows - 1), read AFTER delta update.
  for (uint r = 0u; r < seg.rows; ++r) {
    const uint row = seg.first + r;
    for (uint c = 0u; c < nch; ++c) {
      float acc_l = 0.0f;
      for (int tap = 0; tap < 4; ++tap) {
        const int src = int(r) + tap - 3;
        const float xv = (src < 0)
            ? hist[c][src + 3]
            : float(proj[ulong(seg.first + uint(src)) * a.proj_stride + ch[c]]);
        acc_l = fma(xv, cw_l[c][tap], acc_l);
      }
      float acc_r = 0.0f;
      for (uint tap = 0u; tap < 3u; ++tap) {
        const uint src = r + tap + 1u;
        const float xv = (src < seg.rows)
            ? float(proj[ulong(seg.first + src) * a.proj_stride + ch[c]])
            : 0.0f;
        acc_r = fma(xv, cw_r[c][tap], acc_r);
      }
      const float z = acc_l + acc_r;
      const bfloat act = bfloat(z * bikda_sigmoid(z));
      const uint lc = t + 256u * c;
      (lc < BIKDA_D ? q_buf[r] : lc < 2u * BIKDA_D ? k_buf[r] : v_buf[r])[lc % BIKDA_D] = act;
    }
    if (t < BIKDA_D) {
      const float g = float(fgate[ulong(row) * a.gate_stride + hl * BIKDA_D + t]) + w.dt_bias[h * BIKDA_D + t];
      a_buf[r][t] = precise::exp(a.lower_bound * bikda_sigmoid(A * g));
    }
    if (t == 0u) beta_buf[r] = bikda_sigmoid(float(braw[ulong(row) * a.heads + hl]));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float qn[4], kn[4], av[4], ss_q = 0.0f, ss_k = 0.0f;
    for (int i = 0; i < 4; ++i) {
      qn[i] = float(q_buf[r][4u * lane + uint(i)]);
      kn[i] = float(k_buf[r][4u * lane + uint(i)]);
      av[i] = a_buf[r][4u * lane + uint(i)];
      ss_q = fma(qn[i], qn[i], ss_q);
      ss_k = fma(kn[i], kn[i], ss_k);
    }
    const float rq = precise::sqrt(simd_sum(ss_q) + 1e-6f);
    const float rk = precise::sqrt(simd_sum(ss_k) + 1e-6f);
    for (int i = 0; i < 4; ++i) {
      qn[i] = qn[i] / rq * 0.08838834764831845f;
      kn[i] = kn[i] / rk;
    }
    const float b_r = beta_buf[r];
    float u[16];
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
      for (int i = 0; i < 4; ++i) p = fma(st[j][i] * av[i], kn[i], p);
      u[j] = (float(v_buf[r][16u * sg + uint(j)]) - simd_sum(p)) * b_r;
    }
    bikda_update(st, av, kn, u);
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
      for (int i = 0; i < 4; ++i) p = fma(st[j][i], qn[i], p);
      const float val = simd_sum(p);
      if (lane == 0u) o_fwd[r][16u * sg + uint(j)] = val;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: Reverse scan (r = seg.rows - 1 .. 0) from zero state, reusing cached q/k/v/a/beta.
  for (int j = 0; j < 16; ++j)
    for (int i = 0; i < 4; ++i) st[j][i] = 0.0f;

  for (uint step = 0u; step < seg.rows; ++step) {
    const uint r = seg.rows - 1u - step;
    const uint row = seg.first + r;
    float qn[4], kn[4], av[4], ss_q = 0.0f, ss_k = 0.0f;
    for (int i = 0; i < 4; ++i) {
      qn[i] = float(q_buf[r][4u * lane + uint(i)]);
      kn[i] = float(k_buf[r][4u * lane + uint(i)]);
      av[i] = a_buf[r][4u * lane + uint(i)];
      ss_q = fma(qn[i], qn[i], ss_q);
      ss_k = fma(kn[i], kn[i], ss_k);
    }
    const float rq = precise::sqrt(simd_sum(ss_q) + 1e-6f);
    const float rk = precise::sqrt(simd_sum(ss_k) + 1e-6f);
    for (int i = 0; i < 4; ++i) {
      qn[i] = qn[i] / rq * 0.08838834764831845f;
      kn[i] = kn[i] / rk;
    }
    const float b_r = beta_buf[r];
    float o[16], u[16];
    for (int j = 0; j < 16; ++j) {
      float pr = 0.0f;
      for (int i = 0; i < 4; ++i) pr = fma(st[j][i], qn[i], pr);
      const float rev = simd_sum(pr);
      o[j] = float(bfloat(o_fwd[r][16u * sg + uint(j)] + rev));
    }
    for (int j = 0; j < 16; ++j) {
      float p = 0.0f;
      for (int i = 0; i < 4; ++i) p = fma(st[j][i] * av[i], kn[i], p);
      u[j] = (float(v_buf[r][16u * sg + uint(j)]) - simd_sum(p)) * b_r;
    }
    bikda_update(st, av, kn, u);

    float ss = 0.0f;
    for (int j = 0; j < 16; ++j) ss = fma(o[j], o[j], ss);
    if (lane == 0u) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint g = 0u; g < 8u; ++g) var += part[g];
    const float rstd = 1.0f / precise::sqrt(var / float(BIKDA_D) + a.eps);
    if (lane < 16u) {
      const uint v = 16u * sg + lane;
      const float gate = bikda_sigmoid(float(g2[ulong(row) * a.gate_stride + hl * BIKDA_D + v]));
      y[ulong(row) * a.out_stride + hl * BIKDA_D + v] = bfloat(o[lane] * rstd * w.o_norm[v] * gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

struct Llada3ShortlistArgs {
  uint rows;
  uint vocab;
  uint row_offset;
  uint pad;
};

inline bool shortlist_better(float av, uint aid, float bv, uint bid) {
  if (bid == 0xFFFFFFFFu) return aid != 0xFFFFFFFFu;
  if (aid == 0xFFFFFFFFu) return false;
  const bool an = isnan(av), bn = isnan(bv);
  if (an != bn) return !an;
  if (an) return aid < bid;
  return (av > bv) || (av == bv && aid < bid);
}

// Exact LLaDA3 TVCE global top-20 shortlist + full-vocab logsumexp (per-simdgroup top-20 + 8-way merge).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_ling_llada3_shortlist(
    device const bfloat* logits [[buffer(0)]],
    device uint* out_ids [[buffer(1)]],
    device float* out_lp [[buffer(2)]],
    constant Llada3ShortlistArgs& a [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows || a.vocab < 512u || (a.vocab & 255u) != 0u) return;

  constexpr uint POOL = 20u;
  threadgroup float w_val[8][POOL];
  threadgroup uint w_id[8][POOL];
  threadgroup float sg_max[8];
  threadgroup float sg_sum[8];

  if (lane == 0u) {
    for (uint j = 0u; j < POOL; ++j) {
      w_val[sg][j] = -INFINITY;
      w_id[sg][j] = 0xFFFFFFFFu;
    }
  }
  float sg_min = -INFINITY;
  uint sg_min_id = 0xFFFFFFFFu;

  device const bfloat* src = logits + ulong(row + a.row_offset) * a.vocab;
  const uint steps = a.vocab >> 8u;

  // Pass 1: coalesced full-vocab scan; each simdgroup maintains its exact sorted top-20 and local max.
  float local_max = -INFINITY;
  for (uint k = 0u; k < steps; ++k) {
    const uint gid = k * 256u + tid;
    const float v = float(src[ulong(gid)]);
    if (v > local_max) local_max = v;
    const bool hit = shortlist_better(v, gid, sg_min, sg_min_id);
    uint mask = uint(ulong(simd_vote::vote_t(simd_ballot(hit))));
    if (mask != 0u) {
      while (mask != 0u) {
        const uint src_lane = ctz(mask);
        mask &= (mask - 1u);
        const float cv = simd_shuffle(v, ushort(src_lane));
        const uint cid = simd_shuffle(gid, ushort(src_lane));
        if (lane == 0u && shortlist_better(cv, cid, w_val[sg][POOL - 1u], w_id[sg][POOL - 1u])) {
          uint pos = POOL - 1u;
          while (pos > 0u && shortlist_better(cv, cid, w_val[sg][pos - 1u], w_id[sg][pos - 1u])) {
            w_val[sg][pos] = w_val[sg][pos - 1u];
            w_id[sg][pos] = w_id[sg][pos - 1u];
            --pos;
          }
          w_val[sg][pos] = cv;
          w_id[sg][pos] = cid;
        }
      }
      sg_min = simd_shuffle((lane == 0u) ? w_val[sg][POOL - 1u] : 0.0f, ushort(0u));
      sg_min_id = simd_shuffle((lane == 0u) ? w_id[sg][POOL - 1u] : 0u, ushort(0u));
    }
  }

  const float sm = simd_max(local_max);
  if (lane == 0u) sg_max[sg] = sm;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float gmax = -INFINITY;
  for (uint i = 0u; i < 8u; ++i) gmax = max(gmax, sg_max[i]);

  // Pass 2: full-vocabulary logsumexp across all 256 threads.
  float local_sum = 0.0f;
  for (uint k = 0u; k < steps; ++k) {
    const float v = float(src[ulong(k) * 256ul + tid]);
    if (isfinite(v)) local_sum += precise::exp(v - gmax);
  }
  const float ss = simd_sum(local_sum);
  if (lane == 0u) sg_sum[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Exact 8-way merge of the 8 sorted per-simdgroup top-20 lists (160 comparisons total).
  if (tid == 0u) {
    float gsum = 0.0f;
    for (uint i = 0u; i < 8u; ++i) gsum += sg_sum[i];
    const float lse = gmax + precise::log(gsum);
    uint head[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    for (uint k = 0u; k < POOL; ++k) {
      uint best_w = 0u;
      bool has_best = false;
      float best_v = -INFINITY;
      uint best_id = 0xFFFFFFFFu;
      for (uint w = 0u; w < 8u; ++w) {
        const uint h = head[w];
        if (h >= POOL) continue;
        const float cv = w_val[w][h];
        const uint cid = w_id[w][h];
        if (!has_best || shortlist_better(cv, cid, best_v, best_id)) {
          has_best = true;
          best_w = w;
          best_v = cv;
          best_id = cid;
        }
      }
      head[best_w]++;
      out_ids[ulong(row) * POOL + k] = best_id;
      out_lp[ulong(row) * POOL + k] = best_v - lse;
    }
  }
}
