// Kimi Delta Attention for a round: per (segment, head) the conv, gates and delta rule run row by row in order.
#include "kimi_common.h"

constant constexpr uint D = 128;
constant constexpr uint TAPS = 4;

struct KdaArgs {
  uint heads, head0, proj_stride, gate_stride, out_stride, log_rows;
  float lower_bound, eps;
};

// A segment: one stream's rows of this round; kept rows of its last logged window are replayed first.
struct KdaSeg {
  uint first, rows, kept, flags, slot;
};

constant constexpr uint SEG_COMMIT = 1;

// One layer's state arenas, slot-major: S [heads][D][D] fp32, conv window [3][3W] bf16, the logged window's rows.
struct KdaState {
  device float* S;
  device bfloat* conv;
  device float* log_a;
  device float* log_k;
  device float* log_u;
  device bfloat* log_x;
};

struct KdaWeights {
  device const float* conv_q;
  device const float* conv_k;
  device const float* conv_v;
  device const float* A_log;
  device const float* dt_bias;
  device const float* o_norm;
};

inline float k3_dot4(float4 a, float4 b) {
  return fma(a.w, b.w, fma(a.z, b.z, fma(a.y, b.y, a.x * b.x)));
}

// The delta rule on one thread's 16 values x 4 keys: decay, then S += k u (u = beta (v - S^T k)).
inline void k3_kda_update(thread float4 (&st)[16], float4 a, float4 kn, thread const float* u) {
  #pragma unroll
  for (int j = 0; j < 16; ++j) {
    const float uj = u[j];
    st[j] = float4(
      fma(kn.x, uj, st[j].x * a.x),
      fma(kn.y, uj, st[j].y * a.y),
      fma(kn.z, uj, st[j].z * a.z),
      fma(kn.w, uj, st[j].w * a.w)
    );
  }
}

kernel void k3_kda(device const bfloat* proj [[buffer(0)]], device const bfloat* fgate [[buffer(1)]],
                   device const bfloat* braw [[buffer(2)]], device const bfloat* g2 [[buffer(3)]],
                   device bfloat* y [[buffer(4)]], device const KdaSeg* segs [[buffer(5)]],
                   constant KdaState& base [[buffer(6)]], constant KdaWeights& w [[buffer(7)]],
                   constant KdaArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float tq[D], tk[D], tv[D], ta[D], part[8];
  threadgroup float beta;
  const uint hl = tg.x, h = a.head0 + hl, W = a.heads * D;
  const KdaSeg seg = segs[tg.y];
  const uint lr = a.log_rows, sz = a.heads * D;
  const KdaState s = {base.S + seg.slot * sz * D, base.conv + seg.slot * 9 * W, base.log_a + seg.slot * lr * sz,
                      base.log_k + seg.slot * lr * sz, base.log_u + seg.slot * lr * sz, base.log_x + seg.slot * lr * 3 * W};
  device float* S = s.S + hl * D * D;
  float4 st[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) st[j] = *(device const float4*)(S + (16 * sg + j) * D + 4 * lane);
  uint ch[2];
  float cw[2][TAPS], win[2][TAPS - 1];
  const uint nch = t < 128 ? 2 : 1;
  for (uint c = 0; c < nch; ++c) {
    const uint lc = t + 256 * c, part3 = lc / D, d = lc % D;
    ch[c] = part3 * W + hl * D + d;
    device const float* cwp = (part3 == 0 ? w.conv_q : part3 == 1 ? w.conv_k : w.conv_v) + (h * D + d) * TAPS;
    for (uint j = 0; j < TAPS; ++j) cw[c][j] = cwp[j];
    for (uint j = 0; j < TAPS - 1; ++j) win[c][j] = float(s.conv[j * 3 * W + ch[c]]);
  }
  for (uint r = 0; r < seg.kept; ++r) {
    const float4 ka = *(device const float4*)(s.log_a + (r * a.heads + hl) * D + 4 * lane);
    const float4 kk = *(device const float4*)(s.log_k + (r * a.heads + hl) * D + 4 * lane);
    float ku[16];
    for (int j = 0; j < 16; ++j) ku[j] = s.log_u[(r * a.heads + hl) * D + 16 * sg + j];
    k3_kda_update(st, ka, kk, ku);
    for (uint c = 0; c < nch; ++c) {
      win[c][0] = win[c][1], win[c][1] = win[c][2];
      win[c][2] = float(s.log_x[r * 3 * W + ch[c]]);
    }
  }
  const float A = precise::exp(w.A_log[h]);
  for (uint r = 0; r <= seg.rows; ++r) {
    if ((r == 0 && seg.kept > 0) || (r == seg.rows && (seg.flags & SEG_COMMIT) != 0)) {
      #pragma unroll
      for (int j = 0; j < 16; ++j) *(device float4*)(S + (16 * sg + j) * D + 4 * lane) = st[j];
      for (uint c = 0; c < nch; ++c)
        for (uint j = 0; j < TAPS - 1; ++j) s.conv[j * 3 * W + ch[c]] = bfloat(win[c][j]);
    }
    if (r == seg.rows) break;
    const uint row = seg.first + r;
    const bool log = (seg.flags & SEG_COMMIT) == 0;
    for (uint c = 0; c < nch; ++c) {
      const float x = float(proj[row * a.proj_stride + ch[c]]);
      float acc = win[c][0] * cw[c][0];
      acc = fma(win[c][1], cw[c][1], acc);
      acc = fma(win[c][2], cw[c][2], acc);
      acc = fma(x, cw[c][3], acc);
      const float act = float(bfloat(acc * k3_sigmoid(acc)));
      const uint lc = t + 256 * c;
      (lc < D ? tq : lc < 2 * D ? tk : tv)[lc % D] = act;
      win[c][0] = win[c][1], win[c][1] = win[c][2], win[c][2] = x;
      if (log) s.log_x[r * 3 * W + ch[c]] = bfloat(x);
    }
    if (t < D) {
      const float g = float(fgate[row * a.gate_stride + hl * D + t]) + w.dt_bias[h * D + t];
      ta[t] = precise::exp(a.lower_bound * k3_sigmoid(A * g));
    }
    if (t == 0) beta = k3_sigmoid(float(braw[row * a.heads + hl]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k4 = 4 * lane;
    float4 qn = float4(tq[k4], tq[k4 + 1], tq[k4 + 2], tq[k4 + 3]);
    float4 kn = float4(tk[k4], tk[k4 + 1], tk[k4 + 2], tk[k4 + 3]);
    const float4 av = float4(ta[k4], ta[k4 + 1], ta[k4 + 2], ta[k4 + 3]);
    const float rq = precise::sqrt(simd_sum(k3_dot4(qn, qn)) + 1e-6f);
    const float rk = precise::sqrt(simd_sum(k3_dot4(kn, kn)) + 1e-6f);
    qn = qn * (0.08838834764831845f / rq);
    kn = kn * (1.0f / rk);
    const float4 ak = av * kn;
    float u[16], o[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      u[j] = (tv[16 * sg + j] - simd_sum(k3_dot4(st[j], ak))) * beta;
    }
    k3_kda_update(st, av, kn, u);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      o[j] = float(bfloat(simd_sum(k3_dot4(st[j], qn))));
    }
    if (log) {
      if (sg == 0) {
        *(device float4*)(s.log_a + (r * a.heads + hl) * D + 4 * lane) = av;
        *(device float4*)(s.log_k + (r * a.heads + hl) * D + 4 * lane) = kn;
      }
      if (lane == 0)
        for (int j = 0; j < 16; ++j) s.log_u[(r * a.heads + hl) * D + 16 * sg + j] = u[j];
    }
    float ss = 0.0f;
    for (int j = 0; j < 16; ++j) ss = fma(o[j], o[j], ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float var = 0.0f;
    for (uint g = 0; g < 8; ++g) var += part[g];
    const float rstd = 1.0f / precise::sqrt(var / float(D) + a.eps);
    if (lane < 16) {
      const uint v = 16 * sg + lane;
      const float gate = k3_sigmoid(float(g2[row * a.gate_stride + hl * D + v]));
      y[row * a.out_stride + hl * D + v] = bfloat(o[lane] * rstd * w.o_norm[v] * gate);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Fast 3-stage zero-barrier prefill KDA (nseg == 1, kept == 0, commit == true, rows >= 64):
// Stage 1: parallel conv1d + SiLU + L2 norm + decay/beta across all (head, row). Grid=(heads, rows, 1), TG=(32,1,1).
kernel void k3_kda_prefill_prep(device const bfloat* proj [[buffer(0)]], device const bfloat* fgate [[buffer(1)]],
                                device const bfloat* braw [[buffer(2)]], device const KdaSeg* segs [[buffer(3)]],
                                device float* tq_all [[buffer(4)]], device float* tk_all [[buffer(5)]],
                                device float* tv_all [[buffer(6)]], device float* ta_all [[buffer(7)]],
                                device float* tb_all [[buffer(8)]], constant KdaState& base [[buffer(9)]],
                                constant KdaWeights& w [[buffer(10)]], constant KdaArgs& a [[buffer(11)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint hl = tg.x, r = tg.y;
  const KdaSeg seg = segs[0];
  if (hl >= a.heads || r >= seg.rows) return;
  const uint h = a.head0 + hl, W = a.heads * D;
  const uint row = seg.first + r;
  device bfloat* conv = base.conv + seg.slot * 9 * W;
  const float A = precise::exp(w.A_log[h]);

  float qv[4], kv[4], vv[4], av[4];
  #pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const uint d = 4 * lane + i;
    // q, k, v causal depthwise conv1d (TAPS=4)
    #pragma unroll
    for (uint p3 = 0; p3 < 3; ++p3) {
      const uint ch = p3 * W + hl * D + d;
      device const float* cwp = (p3 == 0 ? w.conv_q : p3 == 1 ? w.conv_k : w.conv_v) + (h * D + d) * TAPS;
      float x0, x1, x2, x3;
      x3 = float(proj[row * a.proj_stride + ch]);
      x2 = (r >= 1) ? float(proj[(row - 1) * a.proj_stride + ch]) : float(conv[2 * 3 * W + ch]);
      x1 = (r >= 2) ? float(proj[(row - 2) * a.proj_stride + ch]) : float(conv[(1 + r) * 3 * W + ch]);
      x0 = (r >= 3) ? float(proj[(row - 3) * a.proj_stride + ch]) : float(conv[r * 3 * W + ch]);
      float acc = x0 * cwp[0];
      acc = fma(x1, cwp[1], acc);
      acc = fma(x2, cwp[2], acc);
      acc = fma(x3, cwp[3], acc);
      const float act = float(bfloat(acc * k3_sigmoid(acc)));
      if (p3 == 0) qv[i] = act;
      else if (p3 == 1) kv[i] = act;
      else vv[i] = act;
    }
    const float g = float(fgate[row * a.gate_stride + hl * D + d]) + w.dt_bias[h * D + d];
    av[i] = precise::exp(a.lower_bound * k3_sigmoid(A * g));
  }

  float4 q4 = float4(qv[0], qv[1], qv[2], qv[3]);
  float4 k4 = float4(kv[0], kv[1], kv[2], kv[3]);
  const float4 v4 = float4(vv[0], vv[1], vv[2], vv[3]);
  const float4 a4 = float4(av[0], av[1], av[2], av[3]);
  const float rq = precise::sqrt(simd_sum(k3_dot4(q4, q4)) + 1e-6f);
  const float rk = precise::sqrt(simd_sum(k3_dot4(k4, k4)) + 1e-6f);
  q4 = q4 * (0.08838834764831845f / rq);
  k4 = k4 * (1.0f / rk);

  const ulong off = (ulong(r) * a.heads + hl) * D + 4 * lane;
  *(device float4*)(tq_all + off) = q4;
  *(device float4*)(tk_all + off) = k4;
  *(device float4*)(tv_all + off) = v4;
  *(device float4*)(ta_all + off) = a4;
  if (lane == 0) tb_all[ulong(r) * a.heads + hl] = k3_sigmoid(float(braw[row * a.heads + hl]));
}

// Stage 2: Cooperative-TG 32-way V-sliced (8 SGs x 4 V-rows) delta recurrence! Grid=(4, heads, 1), TG=(256,1,1).
// Loads BLK=8 rows of (q, k, a, beta) into TG SRAM once across all 8 SGs (8x fewer global DRAM reads, 0-ULP exact).
[[kernel, max_total_threads_per_threadgroup(256)]] void k3_kda_prefill_scan(
    device const float* tq_all [[buffer(0)]], device const float* tk_all [[buffer(1)]],
    device const float* tv_all [[buffer(2)]], device const float* ta_all [[buffer(3)]],
    device const float* tb_all [[buffer(4)]], device float* to_all [[buffer(5)]],
    device const KdaSeg* segs [[buffer(6)]], constant KdaState& base [[buffer(7)]],
    constant KdaArgs& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]]) {
  constexpr uint BLK = 8u;
  threadgroup float4 sq[BLK][32];
  threadgroup float4 sk[BLK][32];
  threadgroup float4 sa[BLK][32];
  threadgroup float  sb[BLK];

  const uint v0 = (tg.x * 8u + sg) * 4u, hl = tg.y;
  const KdaSeg seg = segs[0];
  if (hl >= a.heads || v0 >= D) return;
  const uint sz = a.heads * D;
  device float* S = base.S + ulong(seg.slot) * sz * D + ulong(hl) * D * D;
  float4 st0 = *(device const float4*)(S + (v0 + 0u) * D + 4u * lane);
  float4 st1 = *(device const float4*)(S + (v0 + 1u) * D + 4u * lane);
  float4 st2 = *(device const float4*)(S + (v0 + 2u) * D + 4u * lane);
  float4 st3 = *(device const float4*)(S + (v0 + 3u) * D + 4u * lane);

  const uint rows = seg.rows;
  const uint ld_r = tid >> 5;
  const uint ld_l = tid & 31u;

  for (uint r0 = 0u; r0 < rows; r0 += BLK) {
    const uint take = min(BLK, rows - r0);
    if (ld_r < take) {
      const ulong off = (ulong(r0 + ld_r) * a.heads + hl) * D + 4u * ld_l;
      sq[ld_r][ld_l] = *(device const float4*)(tq_all + off);
      sk[ld_r][ld_l] = *(device const float4*)(tk_all + off);
      sa[ld_r][ld_l] = *(device const float4*)(ta_all + off);
      if (ld_l == 0u) sb[ld_r] = tb_all[ulong(r0 + ld_r) * a.heads + hl];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < take; ++j) {
      const uint r = r0 + j;
      const ulong off = (ulong(r) * a.heads + hl) * D;
      const float4 qn = sq[j][lane];
      const float4 kn = sk[j][lane];
      const float4 av = sa[j][lane];
      const float beta = sb[j];
      const float4 ak = av * kn;
      const float4 tv = *(device const float4*)(tv_all + off + v0);

      const float u0 = (tv.x - simd_sum(k3_dot4(st0, ak))) * beta;
      st0 = float4(fma(kn.x, u0, st0.x * av.x), fma(kn.y, u0, st0.y * av.y), fma(kn.z, u0, st0.z * av.z), fma(kn.w, u0, st0.w * av.w));
      const float o0 = float(bfloat(simd_sum(k3_dot4(st0, qn))));

      const float u1 = (tv.y - simd_sum(k3_dot4(st1, ak))) * beta;
      st1 = float4(fma(kn.x, u1, st1.x * av.x), fma(kn.y, u1, st1.y * av.y), fma(kn.z, u1, st1.z * av.z), fma(kn.w, u1, st1.w * av.w));
      const float o1 = float(bfloat(simd_sum(k3_dot4(st1, qn))));

      const float u2 = (tv.z - simd_sum(k3_dot4(st2, ak))) * beta;
      st2 = float4(fma(kn.x, u2, st2.x * av.x), fma(kn.y, u2, st2.y * av.y), fma(kn.z, u2, st2.z * av.z), fma(kn.w, u2, st2.w * av.w));
      const float o2 = float(bfloat(simd_sum(k3_dot4(st2, qn))));

      const float u3 = (tv.w - simd_sum(k3_dot4(st3, ak))) * beta;
      st3 = float4(fma(kn.x, u3, st3.x * av.x), fma(kn.y, u3, st3.y * av.y), fma(kn.z, u3, st3.z * av.z), fma(kn.w, u3, st3.w * av.w));
      const float o3 = float(bfloat(simd_sum(k3_dot4(st3, qn))));

      if (lane == 0u) {
        *(device float4*)(to_all + off + v0) = float4(o0, o1, o2, o3);
      }
    }
    if (r0 + BLK < rows) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  *(device float4*)(S + (v0 + 0u) * D + 4u * lane) = st0;
  *(device float4*)(S + (v0 + 1u) * D + 4u * lane) = st1;
  *(device float4*)(S + (v0 + 2u) * D + 4u * lane) = st2;
  *(device float4*)(S + (v0 + 3u) * D + 4u * lane) = st3;
}

// Stage 3: parallel RMSNorm + gated output write + conv window commit (seg.rows >= 16). Grid=(heads, rows, 1), TG=(32,1,1), 0 barriers.
kernel void k3_kda_prefill_onorm(device const float* to_all [[buffer(0)]], device const bfloat* g2 [[buffer(1)]],
                                 device const bfloat* proj [[buffer(2)]], device bfloat* y [[buffer(3)]],
                                 device const KdaSeg* segs [[buffer(4)]], constant KdaState& base [[buffer(5)]],
                                 constant KdaWeights& w [[buffer(6)]], constant KdaArgs& a [[buffer(7)]],
                                 uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const uint hl = tg.x, r = tg.y;
  const KdaSeg seg = segs[0];
  if (hl >= a.heads || r >= seg.rows) return;
  const uint row = seg.first + r;
  const ulong off = (ulong(r) * a.heads + hl) * D + 4 * lane;
  const float4 ov = *(device const float4*)(to_all + off);
  const float var = simd_sum(k3_dot4(ov, ov));
  const float rstd = 1.0f / precise::sqrt(var / float(D) + a.eps);
  #pragma unroll
  for (uint i = 0; i < 4; ++i) {
    const uint v = 4 * lane + i;
    const float gate = k3_sigmoid(float(g2[ulong(row) * a.gate_stride + hl * D + v]));
    y[ulong(row) * a.out_stride + hl * D + v] = bfloat(ov[i] * rstd * w.o_norm[v] * gate);
  }
  if (r == seg.rows - 1) {
    const uint W = a.heads * D;
    device bfloat* conv = base.conv + seg.slot * 9 * W;
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const uint d = 4 * lane + i;
      #pragma unroll
      for (uint p3 = 0; p3 < 3; ++p3) {
        const uint ch = p3 * W + hl * D + d;
        conv[0 * 3 * W + ch] = proj[(row - 2) * a.proj_stride + ch];
        conv[1 * 3 * W + ch] = proj[(row - 1) * a.proj_stride + ch];
        conv[2 * 3 * W + ch] = proj[row * a.proj_stride + ch];
      }
    }
  }
}

// Fast 2-stage 8-way V-split decode KDA (0-ULP bit-exact parity with k3_kda, 1 barrier/layer, 100% race-free):
// Stage 1: ONLY READS conv/log_x/log_a/log_k; updates disjoint S[v0..v0+3] & log_u[v0..v0+3], stages new conv/log_a/log_k/log_x to tmp!
// Grid=(heads, 8, nseg), TG=(128,1,1), 4 V-rows/SG.
[[kernel, max_total_threads_per_threadgroup(128)]] void k3_kda_vsplit2_scan(
    device const bfloat* proj [[buffer(0)]], device const bfloat* fgate [[buffer(1)]],
    device const bfloat* braw [[buffer(2)]], device float* o_buf [[buffer(3)]],
    device float* log_a_tmp [[buffer(4)]], device float* log_k_tmp [[buffer(5)]],
    device bfloat* log_x_tmp [[buffer(6)]], device bfloat* conv_tmp [[buffer(7)]],
    device const KdaSeg* segs [[buffer(8)]], constant KdaState& base [[buffer(9)]],
    constant KdaWeights& w [[buffer(10)]], constant KdaArgs& a [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
) {
  alignas(16) threadgroup float tq[2][D], tk[2][D], tv[2][16], ta[2][D];
  threadgroup float beta[2];
  const uint hl = tg.x, v_blk = tg.y, seg_i = tg.z, h = a.head0 + hl, W = a.heads * D;
  const uint v_tg = v_blk * 16u, v0 = v_tg + sg * 4u;
  const bool is_owner = (v_blk == 0u);
  const KdaSeg seg = segs[seg_i];
  const uint lr = a.log_rows, sz = a.heads * D;
  device float* S = base.S + (seg.slot * a.heads + hl) * D * D;
  device const bfloat* conv = base.conv + seg.slot * 9 * W;
  device const float* log_a = base.log_a + seg.slot * lr * sz;
  device const float* log_k = base.log_k + seg.slot * lr * sz;
  device float* log_u = base.log_u + seg.slot * lr * sz;
  device const bfloat* log_x = base.log_x + seg.slot * lr * 3 * W;
  device bfloat* ctmp = conv_tmp + seg_i * 9 * W;

  float4 st[4];
  #pragma unroll
  for (uint j = 0; j < 4u; ++j) st[j] = *(device const float4*)(S + (v0 + j) * D + 4u * lane);

  const uint ch_q = hl * D + t, ch_k = W + hl * D + t, ch_v = 2u * W + hl * D + t;
  const bool need_v = is_owner || (t >= v_tg && t < v_tg + 16u);
  float cw_q[TAPS], cw_k[TAPS], cw_v[TAPS], win_q[TAPS - 1], win_k[TAPS - 1], win_v[TAPS - 1];
  #pragma unroll
  for (uint j = 0; j < TAPS; ++j) {
    cw_q[j] = w.conv_q[(h * D + t) * TAPS + j];
    cw_k[j] = w.conv_k[(h * D + t) * TAPS + j];
    if (need_v) cw_v[j] = w.conv_v[(h * D + t) * TAPS + j];
  }
  #pragma unroll
  for (uint j = 0; j < TAPS - 1; ++j) {
    win_q[j] = float(conv[j * 3 * W + ch_q]);
    win_k[j] = float(conv[j * 3 * W + ch_k]);
    if (need_v) win_v[j] = float(conv[j * 3 * W + ch_v]);
  }
  for (uint r = 0; r < seg.kept; ++r) {
    const uint loff = (r * a.heads + hl) * D;
    const float4 ka = *(device const float4*)(log_a + loff + 4u * lane);
    const float4 kk = *(device const float4*)(log_k + loff + 4u * lane);
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      const float uj = log_u[loff + v0 + j];
      st[j] = float4(
          fma(kk.x, uj, st[j].x * ka.x), fma(kk.y, uj, st[j].y * ka.y),
          fma(kk.z, uj, st[j].z * ka.z), fma(kk.w, uj, st[j].w * ka.w));
    }
    win_q[0] = win_q[1]; win_q[1] = win_q[2]; win_q[2] = float(log_x[r * 3 * W + ch_q]);
    win_k[0] = win_k[1]; win_k[1] = win_k[2]; win_k[2] = float(log_x[r * 3 * W + ch_k]);
    if (need_v) { win_v[0] = win_v[1]; win_v[1] = win_v[2]; win_v[2] = float(log_x[r * 3 * W + ch_v]); }
  }
  const float A = precise::exp(w.A_log[h]);
  const float dtb = w.dt_bias[h * D + t];
  const bool log = (seg.flags & SEG_COMMIT) == 0;
  for (uint r = 0; r <= seg.rows; ++r) {
    if ((r == 0 && seg.kept > 0) || (r == seg.rows && (seg.flags & SEG_COMMIT) != 0)) {
      #pragma unroll
      for (uint j = 0; j < 4u; ++j) *(device float4*)(S + (v0 + j) * D + 4u * lane) = st[j];
      if (is_owner) {
        for (uint j = 0; j < TAPS - 1; ++j) {
          ctmp[j * 3 * W + ch_q] = bfloat(win_q[j]);
          ctmp[j * 3 * W + ch_k] = bfloat(win_k[j]);
          ctmp[j * 3 * W + ch_v] = bfloat(win_v[j]);
        }
      }
    }
    if (r == seg.rows) break;
    const uint row = seg.first + r;
    const uint bi = r & 1u;
    const float xq = float(proj[row * a.proj_stride + ch_q]);
    const float xk = float(proj[row * a.proj_stride + ch_k]);
    float aq = fma(xq, cw_q[3], fma(win_q[2], cw_q[2], fma(win_q[1], cw_q[1], win_q[0] * cw_q[0])));
    float ak0 = fma(xk, cw_k[3], fma(win_k[2], cw_k[2], fma(win_k[1], cw_k[1], win_k[0] * cw_k[0])));
    tq[bi][t] = float(bfloat(aq * k3_sigmoid(aq)));
    tk[bi][t] = float(bfloat(ak0 * k3_sigmoid(ak0)));
    win_q[0] = win_q[1]; win_q[1] = win_q[2]; win_q[2] = xq;
    win_k[0] = win_k[1]; win_k[1] = win_k[2]; win_k[2] = xk;
    if (need_v) {
      const float xv = float(proj[row * a.proj_stride + ch_v]);
      float av0 = fma(xv, cw_v[3], fma(win_v[2], cw_v[2], fma(win_v[1], cw_v[1], win_v[0] * cw_v[0])));
      if (t >= v_tg && t < v_tg + 16u) tv[bi][t - v_tg] = float(bfloat(av0 * k3_sigmoid(av0)));
      win_v[0] = win_v[1]; win_v[1] = win_v[2]; win_v[2] = xv;
      if (log && is_owner) log_x_tmp[row * 3 * W + ch_v] = bfloat(xv);
    }
    if (log && is_owner) {
      log_x_tmp[row * 3 * W + ch_q] = bfloat(xq);
      log_x_tmp[row * 3 * W + ch_k] = bfloat(xk);
    }
    ta[bi][t] = precise::exp(a.lower_bound * k3_sigmoid(A * (float(fgate[row * a.gate_stride + hl * D + t]) + dtb)));
    if (t == 0) beta[bi] = k3_sigmoid(float(braw[row * a.heads + hl]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint k4 = 4u * lane;
    float4 qn = float4(tq[bi][k4], tq[bi][k4 + 1], tq[bi][k4 + 2], tq[bi][k4 + 3]);
    float4 kn = float4(tk[bi][k4], tk[bi][k4 + 1], tk[bi][k4 + 2], tk[bi][k4 + 3]);
    const float4 av = float4(ta[bi][k4], ta[bi][k4 + 1], ta[bi][k4 + 2], ta[bi][k4 + 3]);
    const float b_val = beta[bi];
    const float rq = precise::sqrt(simd_sum(k3_dot4(qn, qn)) + 1e-6f);
    const float rk = precise::sqrt(simd_sum(k3_dot4(kn, kn)) + 1e-6f);
    qn = qn * (0.08838834764831845f / rq);
    kn = kn * (1.0f / rk);
    const float4 ak = av * kn;
    const uint roff = (row * a.heads + hl) * D;
    if (log && is_owner && sg == 0u) {
      *(device float4*)(log_a_tmp + roff + k4) = av;
      *(device float4*)(log_k_tmp + roff + k4) = kn;
    }
    #pragma unroll
    for (uint j = 0; j < 4u; ++j) {
      const float uj = (tv[bi][sg * 4u + j] - simd_sum(k3_dot4(st[j], ak))) * b_val;
      st[j] = float4(
          fma(kn.x, uj, st[j].x * av.x), fma(kn.y, uj, st[j].y * av.y),
          fma(kn.z, uj, st[j].z * av.z), fma(kn.w, uj, st[j].w * av.w));
      const float oj = float(bfloat(simd_sum(k3_dot4(st[j], qn))));
      if (lane == 0u) {
        o_buf[roff + v0 + j] = oj;
        if (log) log_u[(r * a.heads + hl) * D + v0 + j] = uj;
      }
    }
  }
}

// Stage 2: decode RMSNorm + gated output write + race-free commit of staged conv/log_a/log_k/log_x after barrier!
// Grid=(heads, max(rows_n, nseg), 1), TG=(32,1,1), params={rows_n, nseg}.
[[kernel, max_total_threads_per_threadgroup(32)]] void k3_kda_decode_onorm(
    device const float* to_all [[buffer(0)]], device const bfloat* g2 [[buffer(1)]],
    device bfloat* y [[buffer(2)]], device const float* log_a_tmp [[buffer(3)]],
    device const float* log_k_tmp [[buffer(4)]], device const bfloat* log_x_tmp [[buffer(5)]],
    device const bfloat* conv_tmp [[buffer(6)]], device const KdaSeg* segs [[buffer(7)]],
    constant KdaState& base [[buffer(8)]], constant KdaWeights& w [[buffer(9)]],
    constant KdaArgs& a [[buffer(10)]], constant uint2& rn [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]
) {
  const uint hl = tg.x, idx = tg.y, W = a.heads * D;
  if (hl >= a.heads) return;
  if (idx < rn.x) {
    const ulong off = (ulong(idx) * a.heads + hl) * D + 4u * lane;
    const float4 ov = *(device const float4*)(to_all + off);
    const float var = simd_sum(k3_dot4(ov, ov));
    const float rstd = 1.0f / precise::sqrt(var / float(D) + a.eps);
    #pragma unroll
    for (uint i = 0; i < 4; ++i) {
      const uint v = 4u * lane + i;
      const float gate = k3_sigmoid(float(g2[ulong(idx) * a.gate_stride + hl * D + v]));
      y[ulong(idx) * a.out_stride + hl * D + v] = bfloat(ov[i] * rstd * w.o_norm[v] * gate);
    }
  }
  if (idx < rn.y) {
    const KdaSeg seg = segs[idx];
    const uint lr = a.log_rows, sz = a.heads * D;
    if (seg.kept > 0 || (seg.flags & SEG_COMMIT) != 0) {
      device bfloat* conv = base.conv + seg.slot * 9 * W;
      device const bfloat* ctmp = conv_tmp + idx * 9 * W;
      #pragma unroll
      for (uint j = 0; j < TAPS - 1; ++j) {
        #pragma unroll
        for (uint p = 0; p < 3; ++p) {
          const uint off = j * 3 * W + p * W + hl * D + 4u * lane;
          *(device bfloat4*)(conv + off) = *(device const bfloat4*)(ctmp + off);
        }
      }
    }
    if ((seg.flags & SEG_COMMIT) == 0) {
      device float* log_a = base.log_a + seg.slot * lr * sz;
      device float* log_k = base.log_k + seg.slot * lr * sz;
      device bfloat* log_x = base.log_x + seg.slot * lr * 3 * W;
      for (uint r = 0; r < seg.rows; ++r) {
        const uint row = seg.first + r;
        const uint loff = (r * a.heads + hl) * D + 4u * lane;
        const uint roff = (row * a.heads + hl) * D + 4u * lane;
        *(device float4*)(log_a + loff) = *(device const float4*)(log_a_tmp + roff);
        *(device float4*)(log_k + loff) = *(device const float4*)(log_k_tmp + roff);
        #pragma unroll
        for (uint p = 0; p < 3; ++p) {
          const uint xo = p * W + hl * D + 4u * lane;
          *(device bfloat4*)(log_x + r * 3 * W + xo) = *(device const bfloat4*)(log_x_tmp + row * 3 * W + xo);
        }
      }
    }
  }
}
