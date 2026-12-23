// Single-token SwiGLU MoE kernels: dual-SG qk4 gate+up, fused down_proj+combine, and a one-simdgroup top-K.

// Dual-SG (sg0=gate, sg1=up) qk4 gate+up -> silu(gate)*up; grid (N / 32, top_k, 1) of 64 threads.
kernel void moe_swiglu_gu_qk4_dual(const device bfloat* X [[buffer(0)]],
                                   const device uchar* W_gate [[buffer(1)]],
                                   const device uchar* W_up [[buffer(2)]],
                                   const device uint* expert_inds [[buffer(3)]],
                                   device bfloat* Y [[buffer(4)]],
                                   constant MoeSwigluParams& p [[buffer(5)]],
                                   uint2 grp [[threadgroup_position_in_grid]],
                                   ushort sg [[simdgroup_index_in_threadgroup]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  const uint tile = grp.x;
  const uint k_slot = grp.y;
  const uint base_col = tile * NT;
  if (base_col >= p.N || k_slot >= p.top_k) return;

  const uint e = expert_inds[k_slot];
  const uint G = p.K / GS;
  const uint col0 = uint(lane) >> 1;
  const uint col1 = col0 + 16u;
  const uint half_idx = uint(lane) & 1u;

  const device uchar* w_base = (sg == 0u) ? W_gate : W_up;
  const device uchar* tile_w = w_base + (size_t)e * (size_t)p.code_stride + (size_t)tile * (size_t)G * BLOCK;
  const size_t off0 = (size_t)col0 * 32u + (size_t)half_idx * 16u;
  const size_t off1 = (size_t)col1 * 32u + (size_t)half_idx * 16u;
  const size_t sb_off0 = CODES + (size_t)col0 * 4u;
  const size_t sb_off1 = CODES + (size_t)col1 * 4u;
  const float4 inv_p2 = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint g = 0u; g < G; g++) {
    const device uchar* blk = tile_w + (size_t)g * BLOCK;
    const uint4 w4_0 = *(const device uint4*)(blk + off0);
    const uint4 w4_1 = *(const device uint4*)(blk + off1);
    const uint sb0 = *(const device uint*)(blk + sb_off0);
    const uint sb1 = *(const device uint*)(blk + sb_off1);

    const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + g * GS + half_idx * 32u);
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

  threadgroup float tg_vals[2][NT];
  if (half_idx == 0u) {
    tg_vals[sg][col0] = acc0;
    tg_vals[sg][col1] = acc1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const float gv = tg_vals[0][lane];
    const float uv = tg_vals[1][lane];
    Y[(size_t)k_slot * p.N + base_col + uint(lane)] = bfloat((gv / (1.0f + exp(-gv))) * uv);
  }
}

struct MoeDownCombineParams {
  uint top_k;
  uint K;
  uint N;
  uint G;
  uint has_shared;
  uint shared_gated;
  uint add_res;
  uint _pad;
  ulong expert_stride;
};

// Fused single-token routed down_proj + top-K combine + shared + residual; grid (N / 32, 1, 1) of 128 threads.
kernel void moe_down_combine_qk4(const device bfloat* X_act [[buffer(0)]],
                                 const device uchar* W_down [[buffer(1)]],
                                 const device uint* expert_inds [[buffer(2)]],
                                 const device float* expert_weights [[buffer(3)]],
                                 const device bfloat* shared_out [[buffer(4)]],
                                 const device float* shared_gate [[buffer(5)]],
                                 device bfloat* dst [[buffer(6)]],
                                 constant MoeDownCombineParams& p [[buffer(7)]],
                                 uint tile [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint base_col = tile * NT;
  if (base_col >= p.N) return;

  const uint col0 = uint(lane) >> 1;
  const uint col1 = col0 + 16u;
  const uint half_idx = uint(lane) & 1u;

  const size_t tile_off = (size_t)tile * (size_t)p.G * BLOCK;
  const size_t off0 = (size_t)col0 * 32u + (size_t)half_idx * 16u;
  const size_t off1 = (size_t)col1 * 32u + (size_t)half_idx * 16u;
  const size_t sb_off0 = CODES + (size_t)col0 * 4u;
  const size_t sb_off1 = CODES + (size_t)col1 * 4u;
  const float4 inv_p2 = float4(1.0f, 1.0f / 16.0f, 1.0f / 256.0f, 1.0f / 4096.0f);

  float w0 = 0.0f;
  float w1 = 0.0f;
  for (uint k = uint(sg); k < p.top_k; k += 4u) {
    const uint e = expert_inds[k];
    const float ew = expert_weights[k];
    const device bfloat* x_row = X_act + (size_t)k * p.K;
    const device uchar* tile_w = W_down + (size_t)e * (size_t)p.expert_stride + tile_off;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint g = 0u; g < p.G; g++) {
      const device uchar* blk = tile_w + (size_t)g * BLOCK;
      const uint4 w4_0 = *(const device uint4*)(blk + off0);
      const uint4 w4_1 = *(const device uint4*)(blk + off1);
      const uint sb0 = *(const device uint*)(blk + sb_off0);
      const uint sb1 = *(const device uint*)(blk + sb_off1);

      const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(x_row + g * GS + half_idx * 32u);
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
    w0 = fma(ew, float(bfloat(acc0)), w0);
    w1 = fma(ew, float(bfloat(acc1)), w1);
  }

  threadgroup float tg_w[4][NT];
  if (half_idx == 0u) {
    tg_w[sg][col0] = w0;
    tg_w[sg][col1] = w1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    const uint h = base_col + uint(lane);
    if (h < p.N) {
      float total = ((tg_w[0][lane] + tg_w[1][lane]) + tg_w[2][lane]) + tg_w[3][lane];
      if (p.has_shared != 0u) {
        const float sgate = (p.shared_gated != 0u) ? shared_gate[0] : 1.0f;
        total = fma(sgate, float(shared_out[h]), total);
      }
      if (p.add_res != 0u) total += float(dst[h]);
      dst[h] = bfloat(total);
    }
  }
}

// One-simdgroup top-K router for n_experts <= 128 and n_group <= 1, same tie-breaks; grid (1, rows, 1) of 32.
kernel void moe_topk_select_sg(const device float* logits [[buffer(0)]],
                               const device float* e_bias [[buffer(1)]],
                               device uint* out_inds [[buffer(2)]],
                               device float* out_weights [[buffer(3)]],
                               constant TopkParams& p [[buffer(4)]],
                               uint2 grp [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const uint row = grp.y;
  if (row >= p.rows) return;
  const device float* lrow = logits + (size_t)row * p.n_experts;

  float orig[4];
  float score[4];
  UNROLL for (uint c = 0u; c < 4u; ++c) {
    const uint e = c * 32u + uint(lane);
    orig[c] = -INFINITY;
    score[c] = -INFINITY;
    if (e < p.n_experts) orig[c] = lrow[e];
  }

  if (p.use_softmax != 0u) {
    float lmax = max(max(orig[0], orig[1]), max(orig[2], orig[3]));
    const float gmax = simd_max(lmax);
    float lsum = 0.0f;
    UNROLL for (uint c = 0u; c < 4u; ++c) {
      const uint e = c * 32u + uint(lane);
      if (e < p.n_experts) {
        const float ex = exp(orig[c] - gmax);
        orig[c] = ex;
        lsum += ex;
      } else {
        orig[c] = 0.0f;
      }
    }
    const float inv_sum = 1.0f / (simd_sum(lsum) + 1e-20f);
    UNROLL for (uint c = 0u; c < 4u; ++c) {
      const uint e = c * 32u + uint(lane);
      if (e < p.n_experts) {
        const float pr = orig[c] * inv_sum;
        orig[c] = pr;
        score[c] = router_score((p.has_e_bias != 0u) ? (pr + e_bias[e]) : pr);
      }
    }
  } else {
    UNROLL for (uint c = 0u; c < 4u; ++c) {
      const uint e = c * 32u + uint(lane);
      if (e < p.n_experts) {
        const float sig = 1.0f / (1.0f + exp(-orig[c]));
        orig[c] = sig;
        score[c] = router_score((p.has_e_bias != 0u) ? (sig + e_bias[e]) : sig);
      }
    }
  }

  uint sel_i[16];
  float sel_w[16];
  for (uint k = 0u; k < p.top_k; ++k) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    UNROLL for (uint c = 0u; c < 4u; ++c) {
      const uint e = c * 32u + uint(lane);
      const float v = score[c];
      if (e < p.n_experts && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
    }
    UNROLL for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const uint win_i = min(simd_broadcast(bi, 0), p.n_experts - 1u);
    float win_orig = 0.0f;
    UNROLL for (uint c = 0u; c < 4u; ++c) {
      if (c * 32u + uint(lane) == win_i) {
        win_orig = orig[c];
        score[c] = -INFINITY;
      }
    }
    const float w_val = simd_sum(win_orig);
    if (lane == 0u) {
      sel_i[k] = win_i;
      sel_w[k] = w_val;
    }
  }

  if (lane == 0u) {
    float denom = 1.0f;
    if (p.top_k > 1u && p.norm_topk_prob != 0u) {
      float sum = 0.0f;
      for (uint k = 0u; k < p.top_k; ++k) sum += sel_w[k];
      denom = sum + 1e-20f;
    }
    const size_t base = (size_t)row * p.top_k;
    for (uint k = 0u; k < p.top_k; ++k) {
      out_inds[base + k] = sel_i[k];
      out_weights[base + k] = (sel_w[k] / denom) * p.routed_scaling_factor;
    }
  }
}
