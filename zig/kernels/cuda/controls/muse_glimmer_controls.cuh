// Muse-Glimmer CUDA kernel-contract planted controls (included by contract_controls.cu).
#pragma once

// Muse-Glimmer Gate 1 control: fmaxf drops NaN in vision attention score max.
extern "C" __global__ void __launch_bounds__(128)
tf_ctl_mg_vis_attn_fmax(const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
                        const uint16_t* __restrict__ V, uint16_t* __restrict__ O,
                        const uint2* __restrict__ seg_bounds, uint32_t rows, uint32_t n_heads,
                        uint32_t head_dim, uint32_t full_attn, float sm_scale) {
  (void)head_dim;
  const uint32_t h = blockIdx.x, row0 = blockIdx.y * 4u;
  if (h >= n_heads || row0 >= rows) return;
  const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u, r = row0 + warp;
  const bool valid = r < rows;
  const uint32_t H = n_heads * 96u, h_off = h * 96u;
  uint32_t my_start = 0u, my_end = rows;
  if (full_attn == 0u && valid) { const uint2 sb = seg_bounds[r]; my_start = sb.x; my_end = sb.y; }
  float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
  if (valid) {
    const int64_t qb = static_cast<int64_t>(r) * H + h_off;
    q0 = __fmul_rn(__bfloat162float(__ushort_as_bfloat16(Q[qb + lane])), sm_scale);
    q1 = __fmul_rn(__bfloat162float(__ushort_as_bfloat16(Q[qb + lane + 32u])), sm_scale);
    q2 = __fmul_rn(__bfloat162float(__ushort_as_bfloat16(Q[qb + lane + 64u])), sm_scale);
  }
  float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
  if (valid) {
    for (uint32_t k = my_start; k < my_end; ++k) {
      const int64_t kb = static_cast<int64_t>(k) * H + h_off;
      float p = __fmul_rn(q0, __bfloat162float(__ushort_as_bfloat16(K[kb + lane])));
      p = __fadd_rn(p, __fmul_rn(q1, __bfloat162float(__ushort_as_bfloat16(K[kb + lane + 32u]))));
      p = __fadd_rn(p, __fmul_rn(q2, __bfloat162float(__ushort_as_bfloat16(K[kb + lane + 64u]))));
      const float sc = tf_common::warp_sum(p);
      const float mn = fmaxf(m, sc);
      const float alpha = (m == -INFINITY) ? 0.0f : expf(__fsub_rn(m, mn));
      const float w = isnan(sc) ? 0.0f : expf(__fsub_rn(sc, mn));
      l = __fadd_rn(__fmul_rn(l, alpha), w);
      a0 = __fadd_rn(__fmul_rn(a0, alpha), __fmul_rn(w, __bfloat162float(__ushort_as_bfloat16(V[kb + lane]))));
      a1 = __fadd_rn(__fmul_rn(a1, alpha), __fmul_rn(w, __bfloat162float(__ushort_as_bfloat16(V[kb + lane + 32u]))));
      a2 = __fadd_rn(__fmul_rn(a2, alpha), __fmul_rn(w, __bfloat162float(__ushort_as_bfloat16(V[kb + lane + 64u]))));
      m = mn;
    }
    const float inv_l = (l > 0.0f) ? __fdiv_rn(1.0f, l) : 0.0f;
    const int64_t ob = static_cast<int64_t>(r) * H + h_off;
    O[ob + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(a0, inv_l)));
    O[ob + lane + 32u] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(a1, inv_l)));
    O[ob + lane + 64u] = __bfloat16_as_ushort(__float2bfloat16_rn(__fmul_rn(a2, inv_l)));
  }
}

// Muse-Glimmer Gate 3 control: vision 2D RoPE rounds cos/sin to BF16 before multiplying.
extern "C" __global__ void __launch_bounds__(256)
tf_ctl_mg_vis_rope2d_bf16(uint16_t* __restrict__ Q, uint16_t* __restrict__ K,
                          const float* __restrict__ cos_tbl, const float* __restrict__ sin_tbl,
                          uint32_t rows, uint32_t n_heads, uint32_t head_dim, uint32_t half_dim) {
  const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= n_heads * half_dim || r >= rows) return;
  const uint32_t h = x / half_dim, d = x % half_dim;
  const int64_t rb = static_cast<int64_t>(r) * (n_heads * head_dim) + static_cast<int64_t>(h) * head_dim;
  const int64_t ci = static_cast<int64_t>(r) * half_dim + d;
  const float c = __bfloat162float(__float2bfloat16_rn(cos_tbl[ci]));
  const float s = __bfloat162float(__float2bfloat16_rn(sin_tbl[ci]));
  const float q0 = __bfloat162float(__ushort_as_bfloat16(Q[rb + d]));
  const float q1 = __bfloat162float(__ushort_as_bfloat16(Q[rb + d + half_dim]));
  Q[rb + d] = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(__fmul_rn(q0, c), __fmul_rn(q1, s))));
  Q[rb + d + half_dim] = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__fmul_rn(q1, c), __fmul_rn(q0, s))));
  const float k0 = __bfloat162float(__ushort_as_bfloat16(K[rb + d]));
  const float k1 = __bfloat162float(__ushort_as_bfloat16(K[rb + d + half_dim]));
  K[rb + d] = __bfloat16_as_ushort(__float2bfloat16_rn(__fsub_rn(__fmul_rn(k0, c), __fmul_rn(k1, s))));
  K[rb + d + half_dim] = __bfloat16_as_ushort(__float2bfloat16_rn(__fadd_rn(__fmul_rn(k1, c), __fmul_rn(k0, s))));
}

// Muse-Glimmer Gate 4 control: LayerNorm accumulates variance in FP16 instead of FP32.
extern "C" __global__ void __launch_bounds__(256)
tf_ctl_mg_vis_ln_fp16(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W,
                      const uint16_t* __restrict__ B, uint16_t* __restrict__ Y,
                      uint32_t rows, uint32_t D, float eps) {
  __shared__ float scratch[8];
  const uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const int64_t base = static_cast<int64_t>(r) * D;
  float sum = 0.0f;
  for (uint32_t d = threadIdx.x; d < D; d += 256u) sum = __fadd_rn(sum, __bfloat162float(__ushort_as_bfloat16(X[base + d])));
  const float mean = __fdiv_rn(tf_common::block_sum_serial(sum, scratch), static_cast<float>(D));
  __half vsum_h = __float2half(0.0f);
  for (uint32_t d = threadIdx.x; d < D; d += 256u) {
    const float diff = __fsub_rn(__bfloat162float(__ushort_as_bfloat16(X[base + d])), mean);
    vsum_h = __hadd(vsum_h, __float2half(__fmul_rn(diff, diff)));
  }
  const float vsum = tf_common::block_sum_serial(__half2float(vsum_h), scratch);
  const float inv = rsqrtf(__fadd_rn(__fdiv_rn(vsum, static_cast<float>(D)), eps));
  for (uint32_t d = threadIdx.x; d < D; d += 256u) {
    const float n = __fmul_rn(__fsub_rn(__bfloat162float(__ushort_as_bfloat16(X[base + d])), mean), inv);
    const float val = __fadd_rn(__fmul_rn(n, __bfloat162float(__ushort_as_bfloat16(W[d]))), __bfloat162float(__ushort_as_bfloat16(B[d])));
    Y[base + d] = __bfloat16_as_ushort(__float2bfloat16_rn(val));
  }
}

// Muse-Glimmer Gate 3 control: DFlash-2 BF16 block embed ignores mask_tok and repeats anchor for all rows.
extern "C" __global__ void __launch_bounds__(256)
tf_ctl_mg_df_embed_oob(const uint16_t* __restrict__ table, const uint32_t* __restrict__ anchor_dev,
                       uint16_t* __restrict__ out, int hidden, int vocab, int block, uint32_t mask_tok) {
  (void)mask_tok;
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x, r = static_cast<int>(blockIdx.y);
  if (d >= hidden || r >= block) return;
  const uint32_t tok = anchor_dev[0];
  out[static_cast<int64_t>(r) * hidden + d] = (tok < static_cast<uint32_t>(vocab)) ? table[static_cast<int64_t>(tok) * hidden + d] : 0u;
}
