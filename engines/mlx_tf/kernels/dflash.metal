// Clean-room fused Metal kernels for DFlash2 block-diffusion speculative drafter.
//
// Fuses dynamic 2-tap convolutions with residual adds, RMSNorm, and per-64-group x-sums
// so the entire 5-layer DFlash2 draft frame executes in ~70 dispatches.
#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

constant constexpr uint DHD = 128; // DFlash2 head_dim = 128

struct RowSumsParams {
  uint rows;
  uint width;       // multiple of 64
  uint sums_stride; // multiple of 16
};

// Compute per-64-group sums of a bf16 matrix [rows, width] into sums[width/64, sums_stride].
// Grid: threadgroups (width / 64, rows) of 32 threads.
kernel void dflash_row_sums(const device bfloat* x [[buffer(0)]],
                            device float* sums [[buffer(1)]],
                            constant RowSumsParams& p [[buffer(2)]],
                            uint2 grp [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  const uint g = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;
  const device bfloat* xr = x + (size_t)row * p.width + g * 64;
  const float s = simd_sum(float(xr[lane]) + float(xr[lane + 32]));
  if (lane == 0) sums[(size_t)g * p.sums_stride + row] = s;
}

struct DynConvParams {
  uint rows;
  uint width;       // 5120 (multiple of 64)
  uint conv_group;  // 16
  uint block;       // 16
  uint branch;      // 0 = prepare (pre-sublayer), 1 = finish (post-sublayer)
  uint sums_stride;
  float eps;
};

// Branch 0: Fused 2-tap grouped dynamic causal conv + per-64-group x-sums.
// Grid: threadgroups (width / 64, rows) of 32 threads (1 simdgroup per 64-elem group/row).
kernel void dflash_dyn_conv_sums(const device bfloat* x [[buffer(0)]],
                                 const device bfloat* dyn [[buffer(1)]],
                                 const device bfloat* base_k [[buffer(2)]],
                                 device bfloat* out [[buffer(3)]],
                                 device float* sums [[buffer(4)]],
                                 constant DynConvParams& p [[buffer(5)]],
                                 uint2 grp [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint g64 = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;

  const uint n_cgroups = p.width / p.conv_group;
  const uint dyn_stride = 4 * n_cgroups;
  const uint has_prev = (row % p.block != 0) ? 1u : 0u;
  const device bfloat* dyn_row = dyn + (size_t)row * dyn_stride;
  const device bfloat* bk0 = base_k + (size_t)(p.branch * 2 + 0) * p.width;
  const device bfloat* bk1 = base_k + (size_t)(p.branch * 2 + 1) * p.width;
  const device bfloat* d0_ptr = dyn_row + (p.branch * 2 + 0) * n_cgroups;
  const device bfloat* d1_ptr = dyn_row + (p.branch * 2 + 1) * n_cgroups;

  const uint i0 = g64 * 64 + lane;
  const uint i1 = i0 + 32;
  const uint cg0 = i0 / p.conv_group;
  const uint cg1 = i1 / p.conv_group;

  const float x0_cur = float(x[(size_t)row * p.width + i0]);
  const float x0_prv = has_prev ? float(x[(size_t)(row - 1) * p.width + i0]) : 0.0f;
  const float x1_cur = float(x[(size_t)row * p.width + i1]);
  const float x1_prv = has_prev ? float(x[(size_t)(row - 1) * p.width + i1]) : 0.0f;

  const float y0_f = (float(bk0[i0]) + float(d0_ptr[cg0])) * x0_cur + (float(bk1[i0]) + float(d1_ptr[cg0])) * x0_prv;
  const float y1_f = (float(bk0[i1]) + float(d0_ptr[cg1])) * x1_cur + (float(bk1[i1]) + float(d1_ptr[cg1])) * x1_prv;
  const bfloat y0 = bfloat(y0_f);
  const bfloat y1 = bfloat(y1_f);

  device bfloat* dst = out + (size_t)row * p.width;
  dst[i0] = y0;
  dst[i1] = y1;

  const float gs = simd_sum(float(y0) + float(y1));
  if (lane == 0) sums[(size_t)g64 * p.sums_stride + row] = gs;
}

// Branch 1: Fused 2-tap dynamic causal conv + residual add (`h += conv(x)`) + RMSNorm + group sums.
// 1 threadgroup (256 threads = 8 simdgroups) per row.
kernel void dflash_dyn_conv_add_rms_sums(const device bfloat* x [[buffer(0)]],
                                         const device bfloat* dyn [[buffer(1)]],
                                         const device bfloat* base_k [[buffer(2)]],
                                         device bfloat* h [[buffer(3)]],
                                         const device bfloat* norm_w [[buffer(4)]],
                                         device bfloat* normed [[buffer(5)]],
                                         device float* sums [[buffer(6)]],
                                         constant DynConvParams& p [[buffer(7)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         ushort sg [[simdgroup_index_in_threadgroup]],
                                         ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;

  const uint groups = p.width >> 6;
  const uint n_cgroups = p.width / p.conv_group;
  const uint dyn_stride = 4 * n_cgroups;
  const uint has_prev = (row % p.block != 0) ? 1u : 0u;
  const device bfloat* dyn_row = dyn + (size_t)row * dyn_stride;
  const device bfloat* bk0 = base_k + (size_t)(p.branch * 2 + 0) * p.width;
  const device bfloat* bk1 = base_k + (size_t)(p.branch * 2 + 1) * p.width;
  const device bfloat* d0_ptr = dyn_row + (p.branch * 2 + 0) * n_cgroups;
  const device bfloat* d1_ptr = dyn_row + (p.branch * 2 + 1) * n_cgroups;

  device bfloat* hr = h + (size_t)row * p.width;
  device bfloat* nr = normed + (size_t)row * p.width;

  float sq = 0.0f;
  for (uint g = sg; g < groups; g += 8) {
    const uint i0 = g * 64 + lane;
    const uint i1 = i0 + 32;
    const uint cg0 = i0 / p.conv_group;
    const uint cg1 = i1 / p.conv_group;

    const float x0_cur = float(x[(size_t)row * p.width + i0]);
    const float x0_prv = has_prev ? float(x[(size_t)(row - 1) * p.width + i0]) : 0.0f;
    const float x1_cur = float(x[(size_t)row * p.width + i1]);
    const float x1_prv = has_prev ? float(x[(size_t)(row - 1) * p.width + i1]) : 0.0f;

    const float c0 = (float(bk0[i0]) + float(d0_ptr[cg0])) * x0_cur + (float(bk1[i0]) + float(d1_ptr[cg0])) * x0_prv;
    const float c1 = (float(bk0[i1]) + float(d0_ptr[cg1])) * x1_cur + (float(bk1[i1]) + float(d1_ptr[cg1])) * x1_prv;

    const bfloat v0 = bfloat(float(hr[i0]) + float(bfloat(c0)));
    const bfloat v1 = bfloat(float(hr[i1]) + float(bfloat(c1)));
    hr[i0] = v0;
    hr[i1] = v1;

    const float f0 = float(v0);
    const float f1 = float(v1);
    sq = fma(f0, f0, fma(f1, f1, sq));
  }
  sq = simd_sum(sq);

  threadgroup float sg_sq[8];
  if (lane == 0) sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0) {
    float v = lane < 8 ? sg_sq[lane] : 0.0f;
    float total_sq = simd_sum(v);
    if (lane == 0) sg_sq[0] = rsqrt(total_sq / float(p.width) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sg_sq[0];

  for (uint g = sg; g < groups; g += 8) {
    const uint i0 = g * 64 + lane;
    const uint i1 = i0 + 32;
    const bfloat y0 = bfloat(float(bfloat(float(hr[i0]) * inv)) * float(norm_w[i0]));
    const bfloat y1 = bfloat(float(bfloat(float(hr[i1]) * inv)) * float(norm_w[i1]));
    nr[i0] = y0;
    nr[i1] = y1;
    const float gs = simd_sum(float(y0) + float(y1));
    if (lane == 0) sums[(size_t)g * p.sums_stride + row] = gs;
  }
}

struct DflashPrepParams {
  uint rows;
  uint num_heads;    // 32
  uint num_kv_heads; // 8
  uint qkv_stride;   // 6144 for block (Q+K+V) or 2048 for ctx (K+V)
  uint is_ctx;       // 1 = context K/V only (into sliding ring), 0 = block Q/K/V
  uint base_pos;     // logical position of row 0
  uint window;       // 2048
  float eps;
  uint branch_len;   // 0 = contiguous block, >0 = parallel isolated branches of length branch_len
};

// Fused Q/K RMSNorm + full 128-dim split-half RoPE + KV store for DFlash2 (head_dim = 128).
// Lane l holds pairs (l, l+64) and (l+32, l+96) -> zero shuffles for 128-dim RoPE!
// Grid: threadgroups (is_ctx ? num_kv_heads : (num_heads + num_kv_heads), rows) of 32 threads.
kernel void dflash_qk_rope_store(const device bfloat* qkv_buf [[buffer(0)]],
                                 const device bfloat* q_norm [[buffer(1)]],
                                 const device bfloat* k_norm [[buffer(2)]],
                                 const device float* inv_freq [[buffer(3)]], // [64] f32
                                 device bfloat* q_out [[buffer(4)]],
                                 device bfloat* k_out [[buffer(5)]],
                                 device bfloat* v_out [[buffer(6)]],
                                 constant DflashPrepParams& p [[buffer(7)]],
                                 uint2 grp [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint idx = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;

  const uint logical_row = (p.is_ctx == 0u && p.branch_len != 0u) ? (row % p.branch_len) : row;
  const float pos = float(p.base_pos + logical_row);
  const float a0 = pos * inv_freq[lane];
  const float a1 = pos * inv_freq[lane + 32];
  const float c0 = cos(a0), s0 = sin(a0);
  const float c1 = cos(a1), s1 = sin(a1);

  const device bfloat* row_ptr = qkv_buf + (size_t)row * p.qkv_stride;

  if (p.is_ctx == 0 && idx < p.num_heads) {
    const device bfloat* src = row_ptr + (size_t)idx * DHD;
    float v0 = float(src[lane]);
    float v1 = float(src[lane + 32]);
    float v2 = float(src[lane + 64]);
    float v3 = float(src[lane + 96]);
    const float sq = simd_sum(fma(v0, v0, fma(v1, v1, fma(v2, v2, v3 * v3))));
    const float inv = rsqrt(sq / float(DHD) + p.eps);

    v0 = float(bfloat(v0 * inv)) * float(q_norm[lane]);
    v1 = float(bfloat(v1 * inv)) * float(q_norm[lane + 32]);
    v2 = float(bfloat(v2 * inv)) * float(q_norm[lane + 64]);
    v3 = float(bfloat(v3 * inv)) * float(q_norm[lane + 96]);

    device bfloat* dst = q_out + (size_t)(row * p.num_heads + idx) * DHD;
    dst[lane]      = bfloat(v0 * c0 - v2 * s0);
    dst[lane + 64] = bfloat(v2 * c0 + v0 * s0);
    dst[lane + 32] = bfloat(v1 * c1 - v3 * s1);
    dst[lane + 96] = bfloat(v3 * c1 + v1 * s1);
    return;
  }

  const uint kh = (p.is_ctx != 0) ? idx : (idx - p.num_heads);
  const size_t k_off = (p.is_ctx != 0) ? (size_t)kh * DHD : ((size_t)p.num_heads * DHD + (size_t)kh * DHD);
  const size_t v_off = k_off + (size_t)p.num_kv_heads * DHD;
  const device bfloat* ks = row_ptr + k_off;
  const device bfloat* vs = row_ptr + v_off;

  float k0 = float(ks[lane]);
  float k1 = float(ks[lane + 32]);
  float k2 = float(ks[lane + 64]);
  float k3 = float(ks[lane + 96]);
  const float sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
  const float inv = rsqrt(sq / float(DHD) + p.eps);

  k0 = float(bfloat(k0 * inv)) * float(k_norm[lane]);
  k1 = float(bfloat(k1 * inv)) * float(k_norm[lane + 32]);
  k2 = float(bfloat(k2 * inv)) * float(k_norm[lane + 64]);
  k3 = float(bfloat(k3 * inv)) * float(k_norm[lane + 96]);

  const uint dst_slot = (p.is_ctx != 0) ? ((p.base_pos + row) % p.window) : row;
  const size_t dst_base = (size_t)(dst_slot * p.num_kv_heads + kh) * DHD;
  device bfloat* kd = k_out + dst_base;
  device bfloat* vd = v_out + dst_base;

  kd[lane]      = bfloat(k0 * c0 - k2 * s0);
  kd[lane + 64] = bfloat(k2 * c0 + k0 * s0);
  kd[lane + 32] = bfloat(k1 * c1 - k3 * s1);
  kd[lane + 96] = bfloat(k3 * c1 + k1 * s1);

  vd[lane]      = vs[lane];
  vd[lane + 32] = vs[lane + 32];
  vd[lane + 64] = vs[lane + 64];
  vd[lane + 96] = vs[lane + 96];
}

struct DflashAneStoreParams {
  uint rows;
  uint num_kv_heads;
  uint base_pos;
  uint window;
  uint use_keep;
  float eps;
};

// Direct K RMSNorm + 128-dim split-half RoPE + sliding KV ring store from 32-core ANE context output.
// Grid: threadgroups (num_kv_heads, rows) of 32 threads.
kernel void dflash_ane_kv_rope_store(const device bfloat* ane_kv [[buffer(0)]],
                                     const device bfloat* k_norm [[buffer(1)]],
                                     const device float* inv_freq [[buffer(2)]],
                                     const device uint* keep_rows [[buffer(3)]],
                                     device bfloat* k_out [[buffer(4)]],
                                     device bfloat* v_out [[buffer(5)]],
                                     constant DflashAneStoreParams& p [[buffer(6)]],
                                     uint2 grp [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]]) {
  const uint kh = grp.x;
  const uint out_row = grp.y;
  if (out_row >= p.rows) return;
  const uint src_row = (p.use_keep != 0u) ? keep_rows[out_row] : out_row;

  const float pos = float(p.base_pos + out_row);
  const float a0 = pos * inv_freq[lane];
  const float a1 = pos * inv_freq[lane + 32];
  const float c0 = cos(a0), s0 = sin(a0);
  const float c1 = cos(a1), s1 = sin(a1);

  const device bfloat* row_ptr = ane_kv + (size_t)src_row * (size_t)(2u * p.num_kv_heads * DHD);
  const device bfloat* ks = row_ptr + (size_t)kh * DHD;
  const device bfloat* vs = ks + (size_t)p.num_kv_heads * DHD;

  float k0 = float(ks[lane]);
  float k1 = float(ks[lane + 32]);
  float k2 = float(ks[lane + 64]);
  float k3 = float(ks[lane + 96]);
  const float sq = simd_sum(fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3))));
  const float inv = rsqrt(sq / float(DHD) + p.eps);

  k0 = float(bfloat(k0 * inv)) * float(k_norm[lane]);
  k1 = float(bfloat(k1 * inv)) * float(k_norm[lane + 32]);
  k2 = float(bfloat(k2 * inv)) * float(k_norm[lane + 64]);
  k3 = float(bfloat(k3 * inv)) * float(k_norm[lane + 96]);

  const uint dst_slot = (p.base_pos + out_row) % p.window;
  const size_t dst_base = (size_t)(dst_slot * p.num_kv_heads + kh) * DHD;
  device bfloat* kd = k_out + dst_base;
  device bfloat* vd = v_out + dst_base;

  kd[lane]      = bfloat(k0 * c0 - k2 * s0);
  kd[lane + 64] = bfloat(k2 * c0 + k0 * s0);
  kd[lane + 32] = bfloat(k1 * c1 - k3 * s1);
  kd[lane + 96] = bfloat(k3 * c1 + k1 * s1);

  vd[lane]      = vs[lane];
  vd[lane + 32] = vs[lane + 32];
  vd[lane + 64] = vs[lane + 64];
  vd[lane + 96] = vs[lane + 96];
}

struct DflashAttnParams {
  uint block_rows;   // 16
  uint trained_block;// 8
  uint num_heads;    // 32
  uint num_kv_heads; // 8
  uint ctx_begin;    // oldest valid logical position in ctx ring
  uint ctx_end;      // logical position of block row 0 (ctx holds [ctx_begin, ctx_end))
  uint window;       // 2048
  uint sums_stride;
  float scale;       // 1 / sqrt(128)
};

// Fused DFlash2 sliding-window + block GQA FlashAttention + o_proj group-64 sums.
// 4 simdgroups (128 threads) per (head, q_row).
// Grid: threadgroups (num_heads, block_rows) of 128 threads.
kernel void dflash_attn_sums(const device bfloat* q_block [[buffer(0)]],
                             const device bfloat* k_ctx [[buffer(1)]],
                             const device bfloat* v_ctx [[buffer(2)]],
                             const device bfloat* k_block [[buffer(3)]],
                             const device bfloat* v_block [[buffer(4)]],
                             device bfloat* out [[buffer(5)]],
                             device float* sums [[buffer(6)]],
                             constant DflashAttnParams& p [[buffer(7)]],
                             uint2 grp [[threadgroup_position_in_grid]],
                             ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.block_rows) return;

  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const device bfloat* qp = q_block + (size_t)(row * p.num_heads + head) * DHD;
  const float scale_log2e = p.scale * 1.4426950408889634f;
  const float q0 = float(qp[lane]) * scale_log2e;
  const float q1 = float(qp[lane + 32]) * scale_log2e;
  const float q2 = float(qp[lane + 64]) * scale_log2e;
  const float q3 = float(qp[lane + 96]) * scale_log2e;

  // Determine valid sliding-window context range for logical position (ctx_end + row)
  const uint q_pos = p.ctx_end + row;
  const uint win_min = (q_pos + 1 > p.window) ? (q_pos + 1 - p.window) : 0u;
  const uint c_start = max(p.ctx_begin, win_min);
  const uint c_count = (p.ctx_end > c_start) ? (p.ctx_end - c_start) : 0u;
  // Block slots < trained_block (8) only attend within 0..7; slots >= 8 attend to 0..block_rows-1
  const uint b_limit = (row < p.trained_block) ? min(p.trained_block, p.block_rows) : p.block_rows;
  const uint total_k = c_count + b_limit;

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  const size_t kv_stride = (size_t)p.num_kv_heads * DHD;
  const size_t kh_off = (size_t)kv_head * DHD;

  for (uint idx = sg; idx < total_k; idx += 4) {
    const device bfloat* kp;
    const device bfloat* vp;
    if (idx < c_count) {
      const uint slot = (c_start + idx) % p.window;
      kp = k_ctx + (size_t)slot * kv_stride + kh_off;
      vp = v_ctx + (size_t)slot * kv_stride + kh_off;
    } else {
      const uint b_slot = idx - c_count;
      kp = k_block + (size_t)b_slot * kv_stride + kh_off;
      vp = v_block + (size_t)b_slot * kv_stride + kh_off;
    }
    const float dot_p = fma(q0, float(kp[lane]), fma(q1, float(kp[lane + 32]), fma(q2, float(kp[lane + 64]), q3 * float(kp[lane + 96]))));
    const float score = simd_sum(dot_p);
    const float v0 = float(vp[lane]);
    const float v1 = float(vp[lane + 32]);
    const float v2 = float(vp[lane + 64]);
    const float v3 = float(vp[lane + 96]);
    if (score > m_val) {
      const float alpha = (m_val == -INFINITY) ? 0.0f : fast::exp2(m_val - score);
      l_val = fma(l_val, alpha, 1.0f);
      a0 = fma(a0, alpha, v0);
      a1 = fma(a1, alpha, v1);
      a2 = fma(a2, alpha, v2);
      a3 = fma(a3, alpha, v3);
      m_val = score;
    } else {
      const float prob = fast::exp2(score - m_val);
      l_val += prob;
      a0 = fma(prob, v0, a0);
      a1 = fma(prob, v1, a1);
      a2 = fma(prob, v2, a2);
      a3 = fma(prob, v3, a3);
    }
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_acc[4][DHD];

  if (lane == 0) {
    tg_m[sg] = m_val;
    tg_l[sg] = l_val;
  }
  tg_acc[sg][lane] = a0;
  tg_acc[sg][lane + 32] = a1;
  tg_acc[sg][lane + 64] = a2;
  tg_acc[sg][lane + 96] = a3;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg != 0) return;

  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float w[4];
  float gl = 0.0f;
  UNROLL for (uint s = 0; s < 4; s++) {
    w[s] = (tg_l[s] > 0.0f) ? fast::exp2(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w[s];
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  UNROLL for (uint s = 0; s < 4; s++) {
    o0 = fma(tg_acc[s][lane], w[s], o0);
    o1 = fma(tg_acc[s][lane + 32], w[s], o1);
    o2 = fma(tg_acc[s][lane + 64], w[s], o2);
    o3 = fma(tg_acc[s][lane + 96], w[s], o3);
  }
  const bfloat y0 = bfloat(o0 * inv_l);
  const bfloat y1 = bfloat(o1 * inv_l);
  const bfloat y2 = bfloat(o2 * inv_l);
  const bfloat y3 = bfloat(o3 * inv_l);

  device bfloat* op = out + (size_t)(row * p.num_heads + head) * DHD;
  op[lane] = y0;
  op[lane + 32] = y1;
  op[lane + 64] = y2;
  op[lane + 96] = y3;

  // Group 0 = [0..63] (y0, y1); Group 1 = [64..127] (y2, y3)
  const float gs0 = simd_sum(float(y0) + float(y1));
  const float gs1 = simd_sum(float(y2) + float(y3));
  if (lane == 0) {
    sums[(size_t)(head * 2) * p.sums_stride + row] = gs0;
    sums[(size_t)(head * 2 + 1) * p.sums_stride + row] = gs1;
  }
}

// ============================================================================
// GQA 8:1 Split-KV FlashAttention for Ergo-DSpark (64Q / 8KV, block_rows=8, ctx up to 32K!)
// Shares ONE K/V load across all 8 Q-heads x 4 block rows (32x less KV DRAM traffic!)
// and splits context across num_splits TGs to saturate all 80 M5 Ultra GPU cores.
// Grid: threadgroups(num_kv_heads, num_splits, (block_rows + 3) / 4) of 256 threads (8 simdgroups).
// ============================================================================
struct DflashGqaSplitParams {
  uint block_rows;
  uint trained_block;
  uint num_heads;
  uint num_kv_heads;
  uint ctx_begin;
  uint ctx_end;
  uint window;
  uint num_splits;
  uint sums_stride;
  float scale;
  uint branch_len; // 0 = contiguous block, >0 = parallel isolated branches of length branch_len
};

kernel void dflash_attn_gqa_splitk(
    const device bfloat* q_block       [[buffer(0)]],
    const device bfloat* k_ctx         [[buffer(1)]],
    const device bfloat* v_ctx         [[buffer(2)]],
    const device bfloat* k_block       [[buffer(3)]],
    const device bfloat* v_block       [[buffer(4)]],
    device float* partial_acc          [[buffer(5)]],
    device float2* partial_ml          [[buffer(6)]],
    constant DflashGqaSplitParams& p   [[buffer(7)]],
    uint3 grp                          [[threadgroup_position_in_grid]],
    ushort sg                          [[simdgroup_index_in_threadgroup]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
  const uint kv_head = grp.x;
  const uint split   = grp.y;
  const uint r0      = grp.z * 4u;
  if (kv_head >= p.num_kv_heads || split >= p.num_splits || r0 >= p.block_rows) return;

  const uint gqa = p.num_heads / p.num_kv_heads;
  if (uint(sg) >= gqa) return;
  const uint head  = kv_head * gqa + uint(sg);
  const uint b_rem = min(4u, p.block_rows - r0);
  const uint d4    = uint(lane) * 4u;
  const float scale_log2e = p.scale * 1.4426950408889634f;

  float4 qv[4];
  uint   c_start_r[4];
  uint   b_start_r[4];
  uint   b_limit_r[4];
  float  m_val[4];
  float  l_val[4];
  float4 acc[4];
  uint   min_c_start = 0xFFFFFFFFu;
  uint   min_b_start = 0xFFFFFFFFu;
  uint   max_b_limit = 0u;

  UNROLL for (uint r = 0u; r < 4u; ++r) {
    if (r < b_rem) {
      uint row = r0 + r;
      const device bfloat* qp = q_block + (size_t)(row * p.num_heads + head) * DHD;
      qv[r] = float4(*(const device bfloat4*)(qp + d4)) * scale_log2e;
      uint loc = (p.branch_len != 0u) ? (row % p.branch_len) : row;
      uint q_pos = p.ctx_end + loc;
      uint win_min = (q_pos + 1u > p.window) ? (q_pos + 1u - p.window) : 0u;
      uint cs = max(p.ctx_begin, win_min);
      uint bs = (p.branch_len != 0u) ? ((row / p.branch_len) * p.branch_len) : 0u;
      uint bl = (p.branch_len != 0u)
          ? min(bs + p.branch_len, p.block_rows)
          : ((row < p.trained_block) ? min(p.trained_block, p.block_rows) : p.block_rows);
      c_start_r[r] = cs;
      b_start_r[r] = bs;
      b_limit_r[r] = bl;
      min_c_start = min(min_c_start, cs);
      min_b_start = min(min_b_start, bs);
      max_b_limit = max(max_b_limit, bl);
    } else {
      qv[r] = float4(0.0f);
      c_start_r[r] = p.ctx_end;
      b_start_r[r] = p.block_rows;
      b_limit_r[r] = 0u;
    }
    m_val[r] = -INFINITY;
    l_val[r] = 0.0f;
    acc[r]   = float4(0.0f);
  }
  if (min_b_start == 0xFFFFFFFFu) min_b_start = 0u;

  const uint c_total = (p.ctx_end > min_c_start) ? (p.ctx_end - min_c_start) : 0u;
  const uint b_span  = (max_b_limit > min_b_start) ? (max_b_limit - min_b_start) : 0u;
  const uint total_k = c_total + b_span;
  const uint chunk   = (total_k + p.num_splits - 1u) / p.num_splits;
  const uint k_start = split * chunk;
  const uint k_end   = min(total_k, k_start + chunk);

  const size_t kv_stride = (size_t)p.num_kv_heads * DHD;
  const size_t kh_off    = (size_t)kv_head * DHD + d4;

  threadgroup float4 sm_k[8][32]; // 4 KiB
  threadgroup float4 sm_v[8][32]; // 4 KiB

  for (uint idx0 = k_start; idx0 < k_end; idx0 += 8u) {
    const uint n_tok = min(8u, k_end - idx0);
    if (uint(sg) < n_tok) {
      const uint idx = idx0 + uint(sg);
      if (idx < c_total) {
        const uint slot = (min_c_start + idx) % p.window;
        const size_t base = (size_t)slot * kv_stride + kh_off;
        sm_k[sg][lane] = float4(*(const device bfloat4*)(k_ctx + base));
        sm_v[sg][lane] = float4(*(const device bfloat4*)(v_ctx + base));
      } else {
        const uint b_slot = min_b_start + (idx - c_total);
        const size_t base = (size_t)b_slot * kv_stride + kh_off;
        sm_k[sg][lane] = float4(*(const device bfloat4*)(k_block + base));
        sm_v[sg][lane] = float4(*(const device bfloat4*)(v_block + base));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint u = 0u; u < n_tok; ++u) {
      const uint idx = idx0 + u;
      const float4 kv = sm_k[u][lane];
      const float4 vv = sm_v[u][lane];
      UNROLL for (uint r = 0u; r < 4u; ++r) {
        if (r < b_rem) {
          const uint b_pos = min_b_start + (idx - c_total);
          bool valid = (idx < c_total)
              ? ((min_c_start + idx) >= c_start_r[r])
              : (b_pos >= b_start_r[r] && b_pos < b_limit_r[r]);
          if (valid) {
            const float score = simd_sum(dot(qv[r], kv));
            if (score > m_val[r]) {
              const float alpha = (m_val[r] == -INFINITY) ? 0.0f : fast::exp2(m_val[r] - score);
              l_val[r] = fma(l_val[r], alpha, 1.0f);
              acc[r]   = fma(acc[r], float4(alpha), vv);
              m_val[r] = score;
            } else {
              const float prob = fast::exp2(score - m_val[r]);
              l_val[r] += prob;
              acc[r]    = fma(float4(prob), vv, acc[r]);
            }
          }
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  UNROLL for (uint r = 0u; r < 4u; ++r) {
    if (r < b_rem) {
      const ulong slot = (ulong(split) * p.block_rows + ulong(r0 + r)) * p.num_heads + head;
      *(device float4*)(partial_acc + slot * DHD + d4) = acc[r];
      if (lane == 0u) partial_ml[slot] = float2(m_val[r], l_val[r]);
    }
  }
}

// Stage 2 merge + optional o_proj group-64 sums for dflash_attn_gqa_splitk.
// Grid: threadgroups(num_heads, block_rows, 1) of 32 threads.
kernel void dflash_attn_gqa_merge(
    const device float* partial_acc    [[buffer(0)]],
    const device float2* partial_ml    [[buffer(1)]],
    device bfloat* out                 [[buffer(2)]],
    device float* sums                 [[buffer(3)]],
    constant DflashGqaSplitParams& p   [[buffer(4)]],
    uint2 grp                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
  const uint head = grp.x;
  const uint row  = grp.y;
  if (head >= p.num_heads || row >= p.block_rows) return;

  const ulong row_head = ulong(row) * p.num_heads + head;
  const ulong split_stride = ulong(p.block_rows) * p.num_heads;
  const uint d4 = uint(lane) * 4u;

  float gm = -INFINITY;
  for (uint s = 0u; s < p.num_splits; ++s) {
    float2 ml = partial_ml[ulong(s) * split_stride + row_head];
    if (ml.y > 0.0f) gm = max(gm, ml.x);
  }

  float gl = 0.0f;
  float4 o = float4(0.0f);
  for (uint s = 0u; s < p.num_splits; ++s) {
    ulong slot = ulong(s) * split_stride + row_head;
    float2 ml = partial_ml[slot];
    if (ml.y > 0.0f) {
      float w = fast::exp2(ml.x - gm);
      gl += ml.y * w;
      float4 pa = *(const device float4*)(partial_acc + slot * DHD + d4);
      o = fma(pa, float4(w), o);
    }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  const bfloat4 y = bfloat4(o * inv_l);
  device bfloat* op = out + row_head * DHD;
  *(device bfloat4*)(op + d4) = y;

  if (p.sums_stride != 0u) {
    const float s4 = (float(y.x) + float(y.y)) + (float(y.z) + float(y.w));
    const float gs0 = simd_sum((lane < 16u) ? s4 : 0.0f);
    const float gs1 = simd_sum((lane >= 16u) ? s4 : 0.0f);
    if (lane == 0u) {
      sums[(size_t)(head * 2u) * p.sums_stride + row] = gs0;
      sums[(size_t)(head * 2u + 1u) * p.sums_stride + row] = gs1;
    }
  }
}

struct Bf16LinearParams {
  uint rows;
  uint n; // 256
  uint k; // 5120
};

// Small BF16 linear projection for candidate_selector.hidden_projection [256, 5120] -> f32 [rows, 256].
// Grid: threadgroups (n / 8, rows) of 256 threads (8 simdgroups, 1 col per simdgroup).
kernel void dflash_selector_proj(const device bfloat* x [[buffer(0)]],
                                 const device bfloat* w [[buffer(1)]],
                                 device float* y [[buffer(2)]],
                                 constant Bf16LinearParams& p [[buffer(3)]],
                                 uint2 grp [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  const uint col = grp.x * 8 + sg;
  const uint row = grp.y;
  if (col >= p.n || row >= p.rows) return;
  const device bfloat* xr = x + (size_t)row * p.k;
  const device bfloat* wr = w + (size_t)col * p.k;
  float acc = 0.0f;
  for (uint i = lane; i < p.k; i += 32) {
    acc = fma(float(xr[i]), float(wr[i]), acc);
  }
  acc = simd_sum(acc);
  if (lane == 0) y[(size_t)row * p.n + col] = float(bfloat(acc));
}

struct TopkEntry {
  uint token;
  float score;
};

struct TopkParams {
  uint rows;
  uint vocab; // trimmed head_width (98592)
  uint spans; // 16
};

inline bool topkBetter(float a_s, uint a_t, float b_s, uint b_t) {
  return (a_s > b_s) || (a_s == b_s && a_t < b_t);
}

// Stage 1: Divide trimmed vocab into 16 spans per row; each TG extracts top-16 within its span.
// Grid: threadgroups (16, rows) of 256 threads.
kernel void dflash_topk16_span(const device bfloat* logits [[buffer(0)]],
                               device TopkEntry* partials [[buffer(1)]], // [rows][16][16]
                               constant TopkParams& p [[buffer(2)]],
                               uint2 grp [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  const uint span = grp.x;
  const uint row = grp.y;
  if (span >= p.spans || row >= p.rows) return;

  const uint span_len = (p.vocab + p.spans - 1) / p.spans;
  const uint start = span * span_len;
  const uint end = min(p.vocab, start + span_len);
  const device bfloat* lr = logits + (size_t)row * p.vocab;

  // Maintain per-thread top-2 so even densely clustered peaks never miss top-16
  // Actually iterative TG argmax x16 over 256 threads is super fast & exact (16 iterations over 24 items/thread)!
  threadgroup float tg_v[8];
  threadgroup uint tg_i[8];
  threadgroup uint picked[16];

  for (uint k = 0; k < 16; k++) {
    float bv = -INFINITY;
    uint bi = 0xFFFFFFFFu;
    for (uint idx = start + tid; idx < end; idx += 256) {
      bool skip = false;
      for (uint j = 0; j < k; j++) {
        if (picked[j] == idx) { skip = true; break; }
      }
      if (skip) continue;
      const float v = float(lr[idx]);
      if (isfinite(v) && topkBetter(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
      }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      if (topkBetter(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { tg_v[sg] = bv; tg_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      float v = (lane < 8) ? tg_v[lane] : -INFINITY;
      uint idx = (lane < 8) ? tg_i[lane] : 0xFFFFFFFFu;
      for (ushort off = 4; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oi = simd_shuffle_down(idx, off);
        if (topkBetter(ov, oi, v, idx)) { v = ov; idx = oi; }
      }
      if (lane == 0) {
        picked[k] = idx;
        partials[((size_t)row * p.spans + span) * 16 + k] = TopkEntry{ idx, v };
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Stage 2: Merge 16 * 16 = 256 span candidates into final top-16 per row.
// Grid: threadgroups (rows, 1) of 256 threads.
kernel void dflash_topk16_merge(const device TopkEntry* partials [[buffer(0)]],
                                device TopkEntry* out [[buffer(1)]], // [rows][16]
                                constant TopkParams& p [[buffer(2)]],
                                uint row [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const device TopkEntry* src = partials + (size_t)row * 256;

  threadgroup float vals[256];
  threadgroup uint toks[256];
  threadgroup float tg_v[8];
  threadgroup uint tg_i[8];

  vals[tid] = src[tid].score;
  toks[tid] = src[tid].token;
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint k = 0; k < 16; k++) {
    float bv = vals[tid];
    uint bi = toks[tid];
    uint bslot = tid;

    for (ushort off = 16; off > 0; off >>= 1) {
      const float ov = simd_shuffle_down(bv, off);
      const uint oi = simd_shuffle_down(bi, off);
      const uint os = simd_shuffle_down(bslot, off);
      if (topkBetter(ov, oi, bv, bi)) { bv = ov; bi = oi; bslot = os; }
    }
    if (lane == 0) { tg_v[sg] = bv; tg_i[sg] = bslot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0) {
      uint slot = (lane < 8) ? tg_i[lane] : 0;
      float v = (lane < 8) ? tg_v[lane] : -INFINITY;
      uint tok = (lane < 8) ? toks[slot] : 0xFFFFFFFFu;
      for (ushort off = 4; off > 0; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint ot = simd_shuffle_down(tok, off);
        const uint os = simd_shuffle_down(slot, off);
        if (topkBetter(ov, ot, v, tok)) { v = ov; tok = ot; slot = os; }
      }
      if (lane == 0) {
        out[(size_t)row * 16 + k] = TopkEntry{ tok, v };
        vals[slot] = -INFINITY;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Ergo-DSpark Speculative Drafter Kernels (F32/BF16 Embed + Coalesced Markov + Confidence)
// ============================================================================

struct ErgoDsparkEmbedParams {
  uint rows;
  uint hidden;
  uint embed_dtype; // 0 = f32 (Ergo tok_embeddings.weight), 1 = bf16
};

// Grid: threads(hidden, rows) of (256, 1).
kernel void ergo_dspark_embed_f32(
    const device uint* tokens         [[buffer(0)]],
    const device void* embed_raw      [[buffer(1)]],
    device bfloat* out                [[buffer(2)]],
    constant ErgoDsparkEmbedParams& p [[buffer(3)]],
    uint2 tid                         [[thread_position_in_grid]]) {
  const uint c = tid.x;
  const uint row = tid.y;
  if (c >= p.hidden || row >= p.rows) return;
  const uint tok = tokens[row];
  const size_t idx = (size_t)tok * p.hidden + c;
  const bfloat val = (p.embed_dtype == 0u)
      ? bfloat(((const device float*)embed_raw)[idx])
      : ((const device bfloat*)embed_raw)[idx];
  out[(size_t)row * p.hidden + c] = val;
}

struct ErgoMarkovParams {
  uint vocab;      // 262144
  uint rank;       // 256
  uint hidden;     // 8192
  uint step;       // 0..7 (reads seq_tokens[step], writes seq_tokens[step+1] & conf_out[step])
  uint logit_row;  // row in base_logits & h_src (step if sample_from_anchor, else step+1)
  uint chunks;     // ceil(vocab / 256)
};

// Stage 1: Coalesced 128-bit uint4 Markov W2 dot W1[prev] + base_logits argmax partials.
// Grid: threadgroups(chunks, 1, 1) of 256 threads (8 simdgroups, 32 vocab rows/sg).
kernel void ergo_dspark_markov_stage1(
    const device bfloat* base_logits [[buffer(0)]],
    const device bfloat* markov_w1   [[buffer(1)]],
    const device uint4* markov_w2_u4 [[buffer(2)]],
    const device uint* seq_tokens    [[buffer(3)]],
    device float* part_val           [[buffer(4)]],
    device uint* part_idx            [[buffer(5)]],
    constant ErgoMarkovParams& p     [[buffer(6)]],
    uint grp                         [[threadgroup_position_in_grid]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]) {
  const uint prev = seq_tokens[p.step];
  // rank == 256 -> 32 lanes x 8 bf16 = 256 elements loaded once into registers (zero TG reads!)
  const device uint4* w1_row = (const device uint4*)(markov_w1 + (size_t)prev * p.rank);
  const uint4 ev = w1_row[lane];
  const float e0 = as_type<float>((ev.x & 0xFFFFu) << 16);
  const float e1 = as_type<float>(ev.x & 0xFFFF0000u);
  const float e2 = as_type<float>((ev.y & 0xFFFFu) << 16);
  const float e3 = as_type<float>(ev.y & 0xFFFF0000u);
  const float e4 = as_type<float>((ev.z & 0xFFFFu) << 16);
  const float e5 = as_type<float>(ev.z & 0xFFFF0000u);
  const float e6 = as_type<float>((ev.w & 0xFFFFu) << 16);
  const float e7 = as_type<float>(ev.w & 0xFFFF0000u);

  const device bfloat* logits_row = base_logits + (size_t)p.logit_row * p.vocab;
  const uint v_start = grp * 256u + uint(sg) * 32u;
  const uint v_end = min(v_start + 32u, p.vocab);

  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint v = v_start; v < v_end; ++v) {
    const uint4 wv = markov_w2_u4[(size_t)v * 32u + lane];
    float acc = 0.0f;
    acc = fma(as_type<float>((wv.x & 0xFFFFu) << 16), e0, acc);
    acc = fma(as_type<float>(wv.x & 0xFFFF0000u),      e1, acc);
    acc = fma(as_type<float>((wv.y & 0xFFFFu) << 16), e2, acc);
    acc = fma(as_type<float>(wv.y & 0xFFFF0000u),      e3, acc);
    acc = fma(as_type<float>((wv.z & 0xFFFFu) << 16), e4, acc);
    acc = fma(as_type<float>(wv.z & 0xFFFF0000u),      e5, acc);
    acc = fma(as_type<float>((wv.w & 0xFFFFu) << 16), e6, acc);
    acc = fma(as_type<float>(wv.w & 0xFFFF0000u),      e7, acc);
    const float bias = simd_sum(acc);
    if (lane == 0u) {
      const float score = float(logits_row[v]) + bias;
      if (score > best_v || (score == best_v && v < best_i)) {
        best_v = score;
        best_i = v;
      }
    }
  }

  threadgroup float sg_val[8];
  threadgroup uint sg_idx[8];
  if (lane == 0u) {
    sg_val[sg] = best_v;
    sg_idx[sg] = best_i;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float bv = sg_val[0];
    uint bi = sg_idx[0];
    UNROLL for (uint s = 1u; s < 8u; ++s) {
      if (sg_val[s] > bv || (sg_val[s] == bv && sg_idx[s] < bi)) {
        bv = sg_val[s];
        bi = sg_idx[s];
      }
    }
    part_val[grp] = bv;
    part_idx[grp] = bi;
  }
}

// Stage 2: Final argmax reduction into seq_tokens[step + 1] + fused Confidence Head sigmoid!
// Grid: threadgroups(1, 1, 1) of 256 threads.
kernel void ergo_dspark_markov_stage2_conf(
    const device float* part_val   [[buffer(0)]],
    const device uint* part_idx    [[buffer(1)]],
    const device bfloat* h_src     [[buffer(2)]], // [block_size, hidden]
    const device bfloat* markov_w1 [[buffer(3)]], // [vocab, rank]
    const device bfloat* conf_w    [[buffer(4)]], // [hidden + rank]
    const device bfloat* conf_bias [[buffer(5)]], // [1]
    device uint* seq_tokens        [[buffer(6)]], // [block_size + 1]
    device float* conf_out         [[buffer(7)]], // [block_size]
    constant ErgoMarkovParams& p   [[buffer(8)]],
    ushort tid                     [[thread_index_in_threadgroup]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]) {
  // 1. Reduce argmax across all chunks
  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  for (uint i = tid; i < p.chunks; i += 256u) {
    const float v = part_val[i];
    const uint idx = part_idx[i];
    if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
  }
  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float ov = simd_shuffle_down(bv, off);
    const uint oi = simd_shuffle_down(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sg_v[8];
  threadgroup uint sg_i[8];
  if (lane == 0u) { sg_v[sg] = bv; sg_i[sg] = bi; }

  // 2. Simultaneously compute confidence_head([h_src[logit_row], W1[prev]])
  const uint prev = seq_tokens[p.step];
  const device bfloat* h_row = h_src + (size_t)p.logit_row * p.hidden;
  const device bfloat* e_row = markov_w1 + (size_t)prev * p.rank;
  float c_acc = 0.0f;
  for (uint i = tid; i < p.hidden; i += 256u) {
    c_acc = fma(float(h_row[i]), float(conf_w[i]), c_acc);
  }
  for (uint i = tid; i < p.rank; i += 256u) {
    c_acc = fma(float(e_row[i]), float(conf_w[p.hidden + i]), c_acc);
  }
  c_acc = simd_sum(c_acc);
  threadgroup float sg_c[8];
  if (lane == 0u) sg_c[sg] = c_acc;

  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u) {
    // Final argmax pick
    float v = (lane < 8u) ? sg_v[lane] : -INFINITY;
    uint idx = (lane < 8u) ? sg_i[lane] : 0xFFFFFFFFu;
    for (ushort off = 4u; off > 0u; off >>= 1) {
      const float ov = simd_shuffle_down(v, off);
      const uint oi = simd_shuffle_down(idx, off);
      if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    const float c_tot = simd_sum((lane < 8u) ? sg_c[lane] : 0.0f);
    if (lane == 0u) {
      seq_tokens[p.step + 1u] = idx;
      const float logit = c_tot + float(conf_bias[0]);
      conf_out[p.step] = 1.0f / (1.0f + exp(-logit));
    }
  }
}

// ============================================================================
// vLLM-style Gathered Top-K Exact BF16 Markov Walk (256x less DRAM, 1-launch 8-step chain!)
// ============================================================================

// Stage A: Coalesced strided Top-2 per 512 buckets -> 1024 exact candidates per block row!
// Grid: threadgroups(16, block_size, 1) of 32 threads (1 simdgroup = 32 contiguous lanes = 64B cache line).
kernel void ergo_dspark_markov_gather_cands(
    const device bfloat* base_logits [[buffer(0)]], // [block_size, vocab]
    device float* cand_val           [[buffer(1)]], // [block_size, 1024]
    device uint* cand_idx            [[buffer(2)]], // [block_size, 1024]
    constant ErgoMarkovParams& p     [[buffer(3)]],
    uint2 grp                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]) {
  const uint row = grp.y;
  const uint b = grp.x * 32u + uint(lane);
  if (b >= 512u) return;

  const device bfloat* logits_row = base_logits + (size_t)row * p.vocab;
  float v1 = -INFINITY, v2 = -INFINITY;
  uint  i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
  for (uint v = b; v < p.vocab; v += 512u) {
    const float val = float(logits_row[v]);
    if (val > v1 || (val == v1 && v < i1)) {
      v2 = v1; i2 = i1;
      v1 = val; i1 = v;
    } else if (val > v2 || (val == v2 && v < i2)) {
      v2 = val; i2 = v;
    }
  }
  const size_t dst = (size_t)row * 1024u + (size_t)b * 2u;
  cand_val[dst + 0u] = v1;
  cand_idx[dst + 0u] = i1;
  cand_val[dst + 1u] = v2;
  cand_idx[dst + 1u] = i2;
}

// Stage B: Single-Launch All-Steps Exact BF16 Gathered Markov + Confidence Head Chain!
// Evaluates all 1024 exact BF16 candidates + confidence sigmoid across all 8 steps in ONE TG (zero inter-step launches!).
// Grid: threadgroups(1, 1, 1) of 1024 threads (32 simdgroups, 32 candidates/sg).
kernel void ergo_dspark_markov_gathered_chain(
    const device float* cand_val     [[buffer(0)]], // [block_size, 1024]
    const device uint* cand_idx      [[buffer(1)]], // [block_size, 1024]
    const device bfloat* markov_w1   [[buffer(2)]], // [vocab, 256]
    const device uint4* markov_w2_u4 [[buffer(3)]], // [vocab, 256] bf16 as uint4
    const device bfloat* h_src       [[buffer(4)]], // [block_size, hidden]
    const device bfloat* conf_w      [[buffer(5)]], // [hidden + rank]
    const device bfloat* conf_bias   [[buffer(6)]], // [1]
    device uint* seq_tokens          [[buffer(7)]], // [block_size + 1]
    device float* conf_out           [[buffer(8)]], // [block_size]
    constant ErgoMarkovParams& p     [[buffer(9)]], // p.step = n_steps, p.logit_row = start_row (0 or 1), p.chunks = 1024
    ushort tid                       [[thread_index_in_threadgroup]],
    ushort sg                        [[simdgroup_index_in_threadgroup]],
    ushort lane                      [[thread_index_in_simdgroup]]) {
  threadgroup float sg_v[32];
  threadgroup uint  sg_i[32];
  threadgroup float sg_c[32];
  threadgroup uint  tg_prev;

  if (tid == 0u) tg_prev = seq_tokens[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < p.step; ++step) {
    const uint prev = tg_prev;
    const uint logit_row = p.logit_row + step;

    // Load exact BF16 W1[prev] (256 dims = 8 bf16/lane)
    const device uint4* w1_row = (const device uint4*)(markov_w1 + (size_t)prev * p.rank);
    const uint4 ev = w1_row[lane];
    const float e0 = as_type<float>((ev.x & 0xFFFFu) << 16);
    const float e1 = as_type<float>(ev.x & 0xFFFF0000u);
    const float e2 = as_type<float>((ev.y & 0xFFFFu) << 16);
    const float e3 = as_type<float>(ev.y & 0xFFFF0000u);
    const float e4 = as_type<float>((ev.z & 0xFFFFu) << 16);
    const float e5 = as_type<float>(ev.z & 0xFFFF0000u);
    const float e6 = as_type<float>((ev.w & 0xFFFFu) << 16);
    const float e7 = as_type<float>(ev.w & 0xFFFF0000u);

    // 1. Evaluate 32 gathered candidates per simdgroup (32 * 32 = 1024 total!)
    const size_t row_base = (size_t)logit_row * p.chunks;
    const uint c_start = uint(sg) * 32u;
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;
    for (uint k = 0u; k < 32u; ++k) {
      const uint c = c_start + k;
      const uint v = cand_idx[row_base + c];
      if (v >= p.vocab) continue;
      const uint4 wv = markov_w2_u4[(size_t)v * 32u + lane];
      float acc = 0.0f;
      acc = fma(as_type<float>((wv.x & 0xFFFFu) << 16), e0, acc);
      acc = fma(as_type<float>(wv.x & 0xFFFF0000u),      e1, acc);
      acc = fma(as_type<float>((wv.y & 0xFFFFu) << 16), e2, acc);
      acc = fma(as_type<float>(wv.y & 0xFFFF0000u),      e3, acc);
      acc = fma(as_type<float>((wv.z & 0xFFFFu) << 16), e4, acc);
      acc = fma(as_type<float>(wv.z & 0xFFFF0000u),      e5, acc);
      acc = fma(as_type<float>((wv.w & 0xFFFFu) << 16), e6, acc);
      acc = fma(as_type<float>(wv.w & 0xFFFF0000u),      e7, acc);
      const float bias = simd_sum(acc);
      if (lane == 0u) {
        const float score = cand_val[row_base + c] + bias;
        if (score > best_v || (score == best_v && v < best_i)) {
          best_v = score;
          best_i = v;
        }
      }
    }
    if (lane == 0u) {
      sg_v[sg] = best_v;
      sg_i[sg] = best_i;
    }

    // 2. Simultaneously compute confidence_head([h_src[logit_row], W1[prev]]) across all 1024 threads!
    const device bfloat* h_row = h_src + (size_t)logit_row * p.hidden;
    const device bfloat* e_row = markov_w1 + (size_t)prev * p.rank;
    float c_acc = 0.0f;
    for (uint i = tid; i < p.hidden; i += 1024u) {
      c_acc = fma(float(h_row[i]), float(conf_w[i]), c_acc);
    }
    if (uint(tid) < p.rank) {
      c_acc = fma(float(e_row[tid]), float(conf_w[p.hidden + tid]), c_acc);
    }
    c_acc = simd_sum(c_acc);
    if (lane == 0u) sg_c[sg] = c_acc;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
      float v = sg_v[lane];
      uint idx = sg_i[lane];
      for (ushort off = 16u; off > 0u; off >>= 1) {
        const float ov = simd_shuffle_down(v, off);
        const uint oi = simd_shuffle_down(idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
      }
      const float c_tot = simd_sum(sg_c[lane]);
      if (lane == 0u) {
        seq_tokens[step + 1u] = idx;
        tg_prev = idx;
        const float logit = c_tot + float(conf_bias[0]);
        conf_out[step] = 1.0f / (1.0f + exp(-logit));
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// ============================================================================
// Fused Q8_G64 Producer Kernels for Ergo-DSpark (eliminates 21 quant launches + 21 barriers!)
// Exact bit-for-bit Q8_G64 output vs separate producer + bf16_quant_x_i8_g64!
// ============================================================================
struct DflashNormParams {
  uint rows;
  uint hidden;
  uint sums_stride;
  float eps;
};

struct DflashMlpActParams {
  uint rows;
  uint inter;
  uint sums_stride;
};

// 1. Fused RMSNorm + Per-Group-64 Symmetric INT8 Activation Quantization.
//    Grid: threadgroups(rows, 1, 1) of 256 threads (8 simdgroups).
kernel void dflash_rms_norm_q8_g64(
    const device bfloat* x         [[buffer(0)]],
    const device bfloat* weight    [[buffer(1)]],
    device bfloat* out             [[buffer(2)]],
    device int8_t* x_i8            [[buffer(3)]],
    device float* x_sc             [[buffer(4)]],
    constant DflashNormParams& p   [[buffer(5)]],
    uint row                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
  if (row >= p.rows) return;
  const device bfloat* xr = x + (size_t)row * p.hidden;
  (void)out;
  device int8_t* qi = x_i8 + (size_t)row * p.hidden;
  const uint groups = p.hidden >> 6;
  device float* qs = x_sc + (size_t)row * groups;

  float sq = 0.0f;
  for (uint g = sg; g < groups; g += 8u) {
    const uint base = g * 64u + lane;
    const float v0 = float(xr[base]);
    const float v1 = float(xr[base + 32u]);
    sq = fma(v0, v0, fma(v1, v1, sq));
  }
  sq = simd_sum(sq);
  threadgroup float sg_sq[8];
  if (lane == 0u) sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sg_sq[lane] : 0.0f;
    float tot = simd_sum(v);
    if (lane == 0u) sg_sq[0] = rsqrt(tot / float(p.hidden) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sg_sq[0];

  for (uint g = sg; g < groups; g += 8u) {
    const uint base = g * 64u + lane;
    const float f0 = float(bfloat(float(xr[base]) * inv * float(weight[base])));
    const float f1 = float(bfloat(float(xr[base + 32u]) * inv * float(weight[base + 32u])));
    const float amax = simd_max(max(abs(f0), abs(f1)));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qi[base]       = int8_t(clamp(rint(f0 * inv_q), -127.0f, 127.0f));
    qi[base + 32u] = int8_t(clamp(rint(f1 * inv_q), -127.0f, 127.0f));
    if (lane == 0u) qs[g] = sc;
  }
}

// 2. Fused In-Place Residual Add + RMSNorm + Per-Group-64 Symmetric INT8 Quantization (single-pass, ZERO normed_buf write!).
//    Grid: threadgroups(rows, 1, 1) of 256 threads (8 simdgroups).
kernel void dflash_add_rms_norm_q8_g64(
    device bfloat* h               [[buffer(0)]],
    const device bfloat* delta     [[buffer(1)]],
    const device bfloat* weight    [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    device int8_t* x_i8            [[buffer(4)]],
    device float* x_sc             [[buffer(5)]],
    constant DflashNormParams& p   [[buffer(6)]],
    uint row                       [[threadgroup_position_in_grid]],
    ushort sg                      [[simdgroup_index_in_threadgroup]],
    ushort lane                    [[thread_index_in_simdgroup]]
) {
  if (row >= p.rows) return;
  device bfloat* hr = h + (size_t)row * p.hidden;
  const device bfloat* dr = delta + (size_t)row * p.hidden;
  (void)out;
  device int8_t* qi = x_i8 + (size_t)row * p.hidden;
  const uint groups = p.hidden >> 6;
  device float* qs = x_sc + (size_t)row * groups;

  float2 reg[16];
  float sq = 0.0f;
  uint k = 0u;
  for (uint g = sg; g < groups; g += 8u, ++k) {
    const uint base = g * 64u + lane;
    const bfloat v0 = bfloat(float(hr[base]) + float(dr[base]));
    const bfloat v1 = bfloat(float(hr[base + 32u]) + float(dr[base + 32u]));
    hr[base] = v0;
    hr[base + 32u] = v1;
    const float f0 = float(v0);
    const float f1 = float(v1);
    reg[k] = float2(f0, f1);
    sq = fma(f0, f0, fma(f1, f1, sq));
  }
  sq = simd_sum(sq);
  threadgroup float sg_sq[8];
  if (lane == 0u) sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u) {
    float v = (lane < 8u) ? sg_sq[lane] : 0.0f;
    float tot = simd_sum(v);
    if (lane == 0u) sg_sq[0] = rsqrt(tot / float(p.hidden) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sg_sq[0];

  k = 0u;
  for (uint g = sg; g < groups; g += 8u, ++k) {
    const uint base = g * 64u + lane;
    const float f0 = float(bfloat(reg[k].x * inv * float(weight[base])));
    const float f1 = float(bfloat(reg[k].y * inv * float(weight[base + 32u])));
    const float amax = simd_max(max(abs(f0), abs(f1)));
    const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    qi[base]       = int8_t(clamp(rint(f0 * inv_q), -127.0f, 127.0f));
    qi[base + 32u] = int8_t(clamp(rint(f1 * inv_q), -127.0f, 127.0f));
    if (lane == 0u) qs[g] = sc;
  }
}

// 3. Fused SwiGLU Activation + Per-Group-64 Symmetric INT8 Quantization (ZERO act_buf DRAM write!).
//    Grid: threadgroups(inter / 64, rows, 1) of 32 threads (zero TG barriers).
kernel void dflash_gu_activate_q8_g64(
    const device bfloat* gate_up     [[buffer(0)]],
    device int8_t* x_i8              [[buffer(1)]],
    device float* x_sc               [[buffer(2)]],
    constant DflashMlpActParams& p   [[buffer(3)]],
    uint2 grp                        [[threadgroup_position_in_grid]],
    ushort lane                      [[thread_index_in_simdgroup]]
) {
  const uint g = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;
  const device bfloat* g_ptr = gate_up + (size_t)row * (2u * p.inter);
  const device bfloat* u_ptr = g_ptr + p.inter;
  const uint i0 = g * 64u + lane;
  const uint i1 = g * 64u + 32u + lane;
  const float gv0 = float(g_ptr[i0]);
  const float gv1 = float(g_ptr[i1]);
  const float uv0 = float(u_ptr[i0]);
  const float uv1 = float(u_ptr[i1]);
  const float f0 = float(bfloat((gv0 / (1.0f + exp(-gv0))) * uv0));
  const float f1 = float(bfloat((gv1 / (1.0f + exp(-gv1))) * uv1));
  const float amax = simd_max(max(abs(f0), abs(f1)));
  const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  device int8_t* qi = x_i8 + (size_t)row * p.inter;
  qi[i0] = int8_t(clamp(rint(f0 * inv_q), -127.0f, 127.0f));
  qi[i1] = int8_t(clamp(rint(f1 * inv_q), -127.0f, 127.0f));
  if (lane == 0u) x_sc[(size_t)row * (p.inter >> 6) + g] = sc;
}

// 4. Fused GQA Split-KV Stage-2 Merge + Per-Group-64 Symmetric INT8 Quantization (ZERO act_buf DRAM write!).
//    Grid: threadgroups(num_heads, block_rows, 1) of 32 threads (2 groups of 64 per head).
kernel void dflash_attn_gqa_merge_q8_g64(
    const device float* partial_acc    [[buffer(0)]],
    const device float2* partial_ml    [[buffer(1)]],
    device int8_t* x_i8                [[buffer(2)]],
    device float* x_sc                 [[buffer(3)]],
    constant DflashGqaSplitParams& p   [[buffer(4)]],
    uint2 grp                          [[threadgroup_position_in_grid]],
    ushort lane                        [[thread_index_in_simdgroup]]
) {
  const uint head = grp.x;
  const uint row  = grp.y;
  if (head >= p.num_heads || row >= p.block_rows) return;

  const ulong row_head = ulong(row) * p.num_heads + head;
  const ulong split_stride = ulong(p.block_rows) * p.num_heads;
  const uint d4 = uint(lane) * 4u;

  float gm = -INFINITY;
  for (uint s = 0u; s < p.num_splits; ++s) {
    float2 ml = partial_ml[ulong(s) * split_stride + row_head];
    if (ml.y > 0.0f) gm = max(gm, ml.x);
  }

  float gl = 0.0f;
  float4 o = float4(0.0f);
  for (uint s = 0u; s < p.num_splits; ++s) {
    ulong slot = ulong(s) * split_stride + row_head;
    float2 ml = partial_ml[slot];
    if (ml.y > 0.0f) {
      float w = fast::exp2(ml.x - gm);
      gl += ml.y * w;
      float4 pa = *(const device float4*)(partial_acc + slot * DHD + d4);
      o = fma(pa, float4(w), o);
    }
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
  const float4 f = float4(bfloat4(o * inv_l));
  const float m4 = max(max(abs(f.x), abs(f.y)), max(abs(f.z), abs(f.w)));
  const float amax0 = simd_max((lane < 16u) ? m4 : 0.0f);
  const float amax1 = simd_max((lane >= 16u) ? m4 : 0.0f);
  const float amax = (lane < 16u) ? amax0 : amax1;
  const float inv_q = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  const float4 q = clamp(rint(f * inv_q), float4(-127.0f), float4(127.0f));
  *(device char4*)(x_i8 + row_head * DHD + d4) = char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
  if (lane == 0u) {
    const size_t n_groups = (size_t)p.num_heads * 2u;
    x_sc[(size_t)row * n_groups + head * 2u]      = (amax0 > 0.0f) ? (amax0 / 127.0f) : 0.0f;
    x_sc[(size_t)row * n_groups + head * 2u + 1u] = (amax1 > 0.0f) ? (amax1 / 127.0f) : 0.0f;
  }
}
