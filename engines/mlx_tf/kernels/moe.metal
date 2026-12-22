// Clean-room Sparse MoE Metal 3.1+ kernels for Nemotron-H (128 experts, top-6, ReLU^2).
//
// Reads the exact same packed 1152-byte (NT=32, GS=64) qk tile layout per expert so both
// single-token decode and multi-token prefill execute 100% GPU-resident with zero CPU sync!
#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

constant constexpr int GS = 64;
constant constexpr int NT = 32;
constant constexpr int SK = 4;
constant constexpr int CODES = NT * GS / 2;   // 1024 bytes
constant constexpr int BLOCK = CODES + NT * 4; // 1152 bytes

struct GateParams {
  uint rows;
  uint hidden;
  uint n_experts;
};

// BF16 router logits: logits[row, e] = dot(X[row], W_gate[e]) in fp32.
// Grid: threadgroups ((n_experts + 3) / 4, rows, 1) of 128 threads (4 simdgroups = 4 experts).
kernel void moe_gate_logits(const device bfloat* X [[buffer(0)]],
                            const device bfloat* W [[buffer(1)]],
                            device float* logits [[buffer(2)]],
                            constant GateParams& p [[buffer(3)]],
                            uint2 grp [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint e = grp.x * 4 + sg;
  const uint row = grp.y;
  if (e >= p.n_experts || row >= p.rows) return;

  const uint k4 = p.hidden / 4;
  const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + (size_t)row * p.hidden);
  const device vec<bfloat, 4>* wp = (const device vec<bfloat, 4>*)(W + (size_t)e * p.hidden);

  float4 acc = float4(0.0f);
  for (uint i = lane; i < k4; i += 32) {
    acc = fma(float4(xp[i]), float4(wp[i]), acc);
  }
  const float sum = simd_sum((acc[0] + acc[1]) + (acc[2] + acc[3]));
  if (lane == 0) {
    logits[(size_t)row * p.n_experts + e] = sum;
  }
}

struct TopkParams {
  uint rows;
  uint n_experts;
  uint top_k;
  uint norm_topk_prob;
  float routed_scaling_factor;
  uint use_softmax; // 0 = sigmoid (Nemotron-H / DeepSeek-V3), 1 = softmax (Qwen3 / Qwen3.5 / Mixtral)
  uint has_e_bias;  // 1 = add e_bias for selection (Nemotron-H / DeepSeek-V3)
  uint n_group;     // >1 = grouped top-k (DeepSeek-V3 / GLM)
  uint topk_group;
};

// Generalized top-k expert router (supports up to 512 experts, sigmoid or softmax, optional e_bias, optional DeepSeek grouped top-k).
// Grid: threadgroups (1, rows, 1) of 128 threads.
kernel void moe_topk_select(const device float* logits [[buffer(0)]],
                            const device float* e_bias [[buffer(1)]],
                            device uint* out_inds [[buffer(2)]],
                            device float* out_weights [[buffer(3)]],
                            constant TopkParams& p [[buffer(4)]],
                            uint2 grp [[threadgroup_position_in_grid]],
                            ushort tid [[thread_index_in_threadgroup]]) {
  const uint row = grp.y;
  if (row >= p.rows) return;

  threadgroup float orig_s[512];
  threadgroup float score_s[512];
  threadgroup float sg_v[4];
  threadgroup uint sg_i[4];

  const ushort sg = tid >> 5;
  const ushort lane = tid & 31;
  const device float* lrow = logits + (size_t)row * p.n_experts;

  if (p.use_softmax != 0) {
    float loc_max = -INFINITY;
    for (uint e = tid; e < p.n_experts; e += 128) loc_max = max(loc_max, lrow[e]);
    loc_max = simd_max(loc_max);
    if (lane == 0) sg_v[sg] = loc_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float gmax = max(max(sg_v[0], sg_v[1]), max(sg_v[2], sg_v[3]));

    float loc_sum = 0.0f;
    for (uint e = tid; e < p.n_experts; e += 128) {
      const float ex = exp(lrow[e] - gmax);
      orig_s[e] = ex;
      loc_sum += ex;
    }
    loc_sum = simd_sum(loc_sum);
    if (lane == 0) sg_v[sg] = loc_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = 1.0f / (sg_v[0] + sg_v[1] + sg_v[2] + sg_v[3] + 1e-20f);
    for (uint e = tid; e < p.n_experts; e += 128) {
      const float pr = orig_s[e] * inv_sum;
      orig_s[e] = pr;
      score_s[e] = router_score((p.has_e_bias != 0) ? (pr + e_bias[e]) : pr);
    }
  } else {
    for (uint e = tid; e < p.n_experts; e += 128) {
      const float sig = 1.0f / (1.0f + exp(-lrow[e]));
      orig_s[e] = sig;
      score_s[e] = router_score((p.has_e_bias != 0) ? (sig + e_bias[e]) : sig);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Optional DeepSeek-V3 / GLM grouped top-k masking
  if (p.n_group > 1 && p.topk_group > 0 && p.topk_group < p.n_group) {
    if (tid == 0) {
      const uint gsz = p.n_experts / p.n_group;
      float gscore[32];
      uint gkeep[32];
      for (uint g = 0; g < p.n_group; g++) {
        float m1 = -INFINITY, m2 = -INFINITY;
        for (uint j = 0; j < gsz; j++) {
          const float v = score_s[g * gsz + j];
          if (v > m1) { m2 = m1; m1 = v; } else if (v > m2) { m2 = v; }
        }
        gscore[g] = m1 + (gsz > 1 ? m2 : 0.0f);
        gkeep[g] = 0;
      }
      for (uint k = 0; k < p.topk_group; k++) {
        float bv = -INFINITY;
        uint bi = 0;
        for (uint g = 0; g < p.n_group; g++) {
          if (gkeep[g] == 0 && gscore[g] > bv) { bv = gscore[g]; bi = g; }
        }
        gkeep[bi] = 1;
      }
      for (uint g = 0; g < p.n_group; g++) {
        if (gkeep[g] == 0) {
          for (uint j = 0; j < gsz; j++) score_s[g * gsz + j] = -INFINITY;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  threadgroup uint sel_idx[16];
  threadgroup float sel_w[16];

  // Exact top-k via iterative parallel argmax.
  for (uint k = 0; k < p.top_k; k++) {
    float best_v = -INFINITY;
    uint best_i = 0xFFFFFFFFu;
    for (uint e = tid; e < p.n_experts; e += 128) {
      const float v = score_s[e];
      if (v > best_v || (v == best_v && e < best_i)) {
        best_v = v;
        best_i = e;
      }
    }

    UNROLL for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(best_v, off);
      const uint oi = simd_shuffle_down(best_i, off);
      if (ov > best_v || (ov == best_v && oi < best_i)) {
        best_v = ov;
        best_i = oi;
      }
    }

    if (lane == 0) {
      sg_v[sg] = best_v;
      sg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
      float fv = sg_v[0];
      uint fi = sg_i[0];
      UNROLL for (uint s = 1; s < 4; s++) {
        if (sg_v[s] > fv || (sg_v[s] == fv && sg_i[s] < fi)) {
          fv = sg_v[s];
          fi = sg_i[s];
        }
      }
      fi = min(fi, p.n_experts - 1u);
      sel_idx[k] = fi;
      sel_w[k] = orig_s[fi];
      score_s[fi] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (tid == 0) {
    float denom = 1.0f;
    if (p.top_k > 1 && p.norm_topk_prob != 0) {
      float sum = 0.0f;
      for (uint k = 0; k < p.top_k; k++) sum += sel_w[k];
      denom = sum + 1e-20f;
    }
    const size_t base = (size_t)row * p.top_k;
    for (uint k = 0; k < p.top_k; k++) {
      out_inds[base + k] = sel_idx[k];
      out_weights[base + k] = (sel_w[k] / denom) * p.routed_scaling_factor;
    }
  }
}

struct Relu2Params {
  uint rows;
  uint width;       // multiple of 64
  uint sums_stride; // 0 = skip sums
};

// ReLU^2 activation + optional group-64 sums (used for Nemotron-H shared expert up_proj).
// Grid: threadgroups (width / 64, rows, 1) of 32 threads.
kernel void relu2_sums(const device bfloat* in [[buffer(0)]],
                       device bfloat* out [[buffer(1)]],
                       device float* sums [[buffer(2)]],
                       constant Relu2Params& p [[buffer(3)]],
                       uint2 grp [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  const uint g = grp.x;
  const uint row = grp.y;
  if (g >= p.width / 64 || row >= p.rows) return;

  const size_t base = (size_t)row * p.width + (size_t)g * 64;
  const float x0 = float(in[base + lane]);
  const float x1 = float(in[base + 32 + lane]);
  const bfloat y0 = bfloat(x0 > 0.0f ? x0 * x0 : 0.0f);
  const bfloat y1 = bfloat(x1 > 0.0f ? x1 * x1 : 0.0f);
  out[base + lane] = y0;
  out[base + 32 + lane] = y1;

  if (p.sums_stride > 0) {
    const float s = simd_sum(float(y0) + float(y1));
    if (lane == 0) {
      sums[(size_t)g * p.sums_stride + row] = s;
    }
  }
}

struct SharedRelu2Params {
  uint K;
  uint N;
  uint G;
};

inline float moe_q4_dot8(uint w, float4 sa, float4 sb) {
  const ushort lo = ushort(w);
  const ushort hi = ushort(w >> 16);
  const float d0 = fma(float(lo & 0x000Fu), sa[0],
                   fma(float(lo & 0x00F0u), sa[1],
                   fma(float(lo & 0x0F00u), sa[2],
                       float(lo & 0xF000u) * sa[3])));
  const float d1 = fma(float(hi & 0x000Fu), sb[0],
                   fma(float(hi & 0x00F0u), sb[1],
                   fma(float(hi & 0x0F00u), sb[2],
                       float(hi & 0xF000u) * sb[3])));
  return d0 + d1;
}

// Dual-simdgroup 100%-contiguous 32-col 128-bit uint4 Fused 1-row GEMV + ReLU^2 for shared expert up_proj.
// Grid: threadgroups (N / 32, 1, 1) of 64 threads (SK = 2).
kernel void qmv_1_relu2(const device bfloat* X [[buffer(0)]],
                        const device uchar* W [[buffer(1)]],
                        device bfloat* Y [[buffer(2)]],
                        constant SharedRelu2Params& p [[buffer(3)]],
                        uint tile [[threadgroup_position_in_grid]],
                        uint slice [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const uint base_col = tile * NT;
  if (base_col >= p.N) return;

  const uint col0 = lane >> 1;
  const uint col1 = col0 + 16;
  const uint half_idx = lane & 1u;

  const device uchar* tile_w = W + (size_t)tile * (size_t)p.G * BLOCK;
  const uint g_first = p.G * slice / 2u;
  const uint g_last = p.G * (slice + 1u) / 2u;
  const size_t off0 = (size_t)col0 * 32 + (size_t)half_idx * 16;
  const size_t off1 = (size_t)col1 * 32 + (size_t)half_idx * 16;
  const size_t sb_off0 = CODES + (size_t)col0 * 4;
  const size_t sb_off1 = CODES + (size_t)col1 * 4;
  const float4 inv_p2 = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (uint g = g_first; g < g_last; g++) {
    const device uchar* blk = tile_w + (size_t)g * BLOCK;
    const uint4 w4_0 = *(const device uint4*)(blk + off0);
    const uint4 w4_1 = *(const device uint4*)(blk + off1);
    const uint sb0 = *(const device uint*)(blk + sb_off0);
    const uint sb1 = *(const device uint*)(blk + sb_off1);

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + g * GS + half_idx * 32);
    float d0 = 0.0f;
    float d1 = 0.0f;
    float4 sum4 = float4(0.0f);

    UNROLL for (int wi = 0; wi < 4; wi++) {
      const float4 xa = float4(xp[wi * 2]);
      const float4 xb = float4(xp[wi * 2 + 1]);
      sum4 += xa + xb;
      const float4 sa = xa * inv_p2;
      const float4 sb_x = xb * inv_p2;
      d0 += moe_q4_dot8(w4_0[wi], sa, sb_x);
      d1 += moe_q4_dot8(w4_1[wi], sa, sb_x);
    }

    const float xsum = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
    acc0 = fma(as_type<float>(sb0 << 16), d0, fma(as_type<float>(sb0 & 0xFFFF0000u), xsum, acc0));
    acc1 = fma(as_type<float>(sb1 << 16), d1, fma(as_type<float>(sb1 & 0xFFFF0000u), xsum, acc1));
  }

  acc0 += simd_shuffle_xor(acc0, 1);
  acc1 += simd_shuffle_xor(acc1, 1);

  threadgroup float partial[2][NT];
  if (half_idx == 0) {
    partial[slice][col0] = acc0;
    partial[slice][col1] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (slice == 0) {
    const float v = float(bfloat(partial[0][lane] + partial[1][lane]));
    Y[base_col + lane] = bfloat(v > 0.0f ? v * v : 0.0f);
  }
}

struct MoeExpertParams {
  uint rows;
  uint top_k;
  uint K;
  uint N;
  uint G;               // K / 64
  uint apply_relu2;     // 1 for fc1, 0 for fc2
  uint x_per_expert;    // 0 for fc1 (shared X[row]), 1 for fc2 (X[row * top_k + slot])
  ulong expert_stride;  // byte stride between packed qk experts in W
};

// Single-simdgroup zero-barrier 100%-contiguous 32-col 128-bit uint4 expert GEMV (fc1+ReLU^2 / fc2).
// Grid: threadgroups (N / 32, top_k, rows) of 32 threads (348..504 SGs on Nemotron-3.5!).
kernel void moe_expert_qmv(const device bfloat* X [[buffer(0)]],
                           const device uchar* W [[buffer(1)]],
                           const device uint* expert_inds [[buffer(2)]],
                           device bfloat* Y [[buffer(3)]],
                           constant MoeExpertParams& p [[buffer(4)]],
                           uint3 grp [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const uint tile = grp.x;
  const uint k_slot = grp.y;
  const uint row = grp.z;
  const uint base_col = tile * NT;
  if (base_col >= p.N || k_slot >= p.top_k || row >= p.rows) return;

  const uint slot_idx = row * p.top_k + k_slot;
  const uint e = expert_inds[slot_idx];

  const uint col0 = lane >> 1;
  const uint col1 = col0 + 16;
  const uint half_idx = lane & 1u;

  const device uchar* tile_w = W + (size_t)e * (size_t)p.expert_stride + (size_t)tile * (size_t)p.G * BLOCK;
  const device bfloat* x_row = X + (size_t)(p.x_per_expert ? slot_idx : row) * p.K;
  const size_t off0 = (size_t)col0 * 32 + (size_t)half_idx * 16;
  const size_t off1 = (size_t)col1 * 32 + (size_t)half_idx * 16;
  const size_t sb_off0 = CODES + (size_t)col0 * 4;
  const size_t sb_off1 = CODES + (size_t)col1 * 4;
  const float4 inv_p2 = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  float acc0 = 0.0f;
  float acc1 = 0.0f;

  for (uint g = 0; g < p.G; g++) {
    const device uchar* blk = tile_w + (size_t)g * BLOCK;
    const uint4 w4_0 = *(const device uint4*)(blk + off0);
    const uint4 w4_1 = *(const device uint4*)(blk + off1);
    const uint sb0 = *(const device uint*)(blk + sb_off0);
    const uint sb1 = *(const device uint*)(blk + sb_off1);

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x_row + g * GS + half_idx * 32);
    float d0 = 0.0f;
    float d1 = 0.0f;
    float4 sum4 = float4(0.0f);

    UNROLL for (int wi = 0; wi < 4; wi++) {
      const float4 xa = float4(xp[wi * 2]);
      const float4 xb = float4(xp[wi * 2 + 1]);
      sum4 += xa + xb;
      const float4 sa = xa * inv_p2;
      const float4 sb_x = xb * inv_p2;
      d0 += moe_q4_dot8(w4_0[wi], sa, sb_x);
      d1 += moe_q4_dot8(w4_1[wi], sa, sb_x);
    }

    const float xsum = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3]);
    acc0 = fma(as_type<float>(sb0 << 16), d0, fma(as_type<float>(sb0 & 0xFFFF0000u), xsum, acc0));
    acc1 = fma(as_type<float>(sb1 << 16), d1, fma(as_type<float>(sb1 & 0xFFFF0000u), xsum, acc1));
  }

  acc0 += simd_shuffle_xor(acc0, 1);
  acc1 += simd_shuffle_xor(acc1, 1);

  if (half_idx == 0) {
    device bfloat* y_out = Y + (size_t)slot_idx * p.N + base_col;
    if (p.apply_relu2 != 0) {
      const float v0 = float(bfloat(acc0));
      const float v1 = float(bfloat(acc1));
      y_out[col0] = bfloat(v0 > 0.0f ? v0 * v0 : 0.0f);
      y_out[col1] = bfloat(v1 > 0.0f ? v1 * v1 : 0.0f);
    } else {
      y_out[col0] = bfloat(acc0);
      y_out[col1] = bfloat(acc1);
    }
  }
}

struct MoeCombineParams {
  uint rows;
  uint hidden;
  uint top_k;
};

// Weighted sum of top-k routed expert outputs + shared expert output -> delta_buf.
// Grid: threads (hidden, rows, 1) with threadgroup (256, 1, 1).
kernel void moe_combine_shared(const device bfloat* moe_out [[buffer(0)]],
                               const device float* expert_weights [[buffer(1)]],
                               device bfloat* delta_buf [[buffer(2)]],
                               constant MoeCombineParams& p [[buffer(3)]],
                               uint2 tid [[thread_position_in_grid]]) {
  const uint col = tid.x;
  const uint row = tid.y;
  if (col >= p.hidden || row >= p.rows) return;

  const size_t base_slot = (size_t)row * p.top_k;
  float acc = 0.0f;
  for (uint k = 0; k < p.top_k; k++) {
    const float w = expert_weights[base_slot + k];
    const float v = float(moe_out[(base_slot + k) * p.hidden + col]);
    acc = fma(v, w, acc);
  }
  const size_t out_idx = (size_t)row * p.hidden + col;
  const float shared = float(delta_buf[out_idx]);
  delta_buf[out_idx] = bfloat(float(bfloat(acc)) + shared);
}
