
// ============================================================================
// Multi-Head Latent Attention (MLA) Kernels for DeepSeek-V2 / V3 / R1 / V3.2
// and GLM-4.7-Flash / GLM-5 (glm4_moe_lite, glm_moe_dsa)
// ============================================================================

struct MlaNormParams {
  uint rows;
  uint dim;
  uint sums_stride;
  uint has_bias;
  float eps;
};

// Arbitrary-width RMSNorm (+ optional bias + optional group-64 sums) for q_a_layernorm.
// Grid: threadgroups (rows, 1, 1) of 256 threads.
kernel void mla_rms_norm_sums(const device bfloat* x [[buffer(0)]],
                              const device bfloat* bias [[buffer(1)]],
                              const device bfloat* weight [[buffer(2)]],
                              device bfloat* out [[buffer(3)]],
                              device float* sums [[buffer(4)]],
                              constant MlaNormParams& p [[buffer(5)]],
                              uint row [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const device bfloat* xr = x + (size_t)row * p.dim;
  device bfloat* yr = out + (size_t)row * p.dim;

  float sq = 0.0f;
  for (uint d = tid; d < p.dim; d += 256) {
    float v = float(xr[d]);
    if (p.has_bias != 0) v += float(bias[d]);
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  threadgroup float sg_sq[8];
  if (lane == 0) sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < 8) ? sg_sq[lane] : 0.0f;
    float tot = simd_sum(v);
    if (lane == 0) sg_sq[0] = rsqrt(tot / float(p.dim) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sg_sq[0];

  for (uint d = tid; d < p.dim; d += 256) {
    float v = float(xr[d]);
    if (p.has_bias != 0) v += float(bias[d]);
    yr[d] = bfloat(v * inv * float(weight[d]));
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (p.sums_stride != 0) {
    const uint groups = p.dim >> 6;
    for (uint g = sg; g < groups; g += 8) {
      const uint base = g * 64 + lane;
      const float gs = simd_sum(float(yr[base]) + float(yr[base + 32]));
      if (lane == 0) sums[(size_t)g * p.sums_stride + row] = gs;
    }
  }
}

struct MlaQPrepParams {
  uint rows;
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint rope_interleaved;
  float rope_mscale;
};

// Copy q_nope and apply RoPE (interleaved or split-half) to q_pe into attn_q_buf.
// Grid: threadgroups (num_heads, rows, 1) of 32 threads.
kernel void mla_q_rope(const device bfloat* q_in [[buffer(0)]],
                       const device float* inv_freq [[buffer(1)]],
                       const device uint* positions [[buffer(2)]],
                       device bfloat* q_out [[buffer(3)]],
                       constant MlaQPrepParams& p [[buffer(4)]],
                       uint2 grp [[threadgroup_position_in_grid]],
                       ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint q_hd = p.qk_nope_dim + p.qk_rope_dim;
  const size_t base = (size_t)(row * p.num_heads + head) * q_hd;
  const device bfloat* src = q_in + base;
  device bfloat* dst = q_out + base;

  for (uint d = lane; d < p.qk_nope_dim; d += 32) {
    dst[d] = src[d];
  }

  const uint half_r = p.qk_rope_dim >> 1;
  const float pos = float(positions[row]);
  const device bfloat* ps = src + p.qk_nope_dim;
  device bfloat* pd = dst + p.qk_nope_dim;
  for (uint i = lane; i < half_r; i += 32) {
    const float angle = pos * inv_freq[i];
    const float c = cos(angle) * p.rope_mscale;
    const float s = sin(angle) * p.rope_mscale;
    if (p.rope_interleaved != 0) {
      const float a = float(ps[2 * i]);
      const float b = float(ps[2 * i + 1]);
      pd[2 * i] = bfloat(a * c - b * s);
      pd[2 * i + 1] = bfloat(b * c + a * s);
    } else {
      const float a = float(ps[i]);
      const float b = float(ps[i + half_r]);
      pd[i] = bfloat(a * c - b * s);
      pd[i + half_r] = bfloat(b * c + a * s);
    }
  }
}

struct MlaKvAParams {
  uint rows;
  uint kv_lora_rank;
  uint qk_rope_dim;
  uint sums_stride;
  uint has_bias;
  uint rope_interleaved;
  float eps;
  float rope_mscale;
};

// RMSNorm kv_a[0..kv_lora_rank] (+ optional group-64 sums) and RoPE kv_a[kv_lora_rank..+qk_rope_dim].
// Grid: threadgroups (rows, 1, 1) of 256 threads.
kernel void mla_kv_a_norm_rope(const device bfloat* kv_a [[buffer(0)]],
                               const device bfloat* kv_a_bias [[buffer(1)]],
                               const device bfloat* kv_norm [[buffer(2)]],
                               const device float* inv_freq [[buffer(3)]],
                               const device uint* positions [[buffer(4)]],
                               device bfloat* kv_lat_out [[buffer(5)]],
                               device bfloat* kpe_out [[buffer(6)]],
                               device float* sums [[buffer(7)]],
                               constant MlaKvAParams& p [[buffer(8)]],
                               uint row [[threadgroup_position_in_grid]],
                               ushort tid [[thread_index_in_threadgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]],
                               ushort lane [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const uint kv_a_stride = p.kv_lora_rank + p.qk_rope_dim;
  const device bfloat* row_in = kv_a + (size_t)row * kv_a_stride;
  device bfloat* lat_dst = kv_lat_out + (size_t)row * p.kv_lora_rank;

  float sq = 0.0f;
  for (uint d = tid; d < p.kv_lora_rank; d += 256) {
    float v = float(row_in[d]);
    if (p.has_bias != 0) v += float(kv_a_bias[d]);
    sq = fma(v, v, sq);
  }
  sq = simd_sum(sq);
  threadgroup float sg_sq[8];
  if (lane == 0) sg_sq[sg] = sq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float v = (lane < 8) ? sg_sq[lane] : 0.0f;
    float tot = simd_sum(v);
    if (lane == 0) sg_sq[0] = rsqrt(tot / float(p.kv_lora_rank) + p.eps);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = sg_sq[0];

  for (uint d = tid; d < p.kv_lora_rank; d += 256) {
    float v = float(row_in[d]);
    if (p.has_bias != 0) v += float(kv_a_bias[d]);
    lat_dst[d] = bfloat(v * inv * float(kv_norm[d]));
  }
  threadgroup_barrier(mem_flags::mem_device);
  if (p.sums_stride != 0) {
    const uint groups = p.kv_lora_rank >> 6;
    for (uint g = sg; g < groups; g += 8) {
      const uint base = g * 64 + lane;
      const float gs = simd_sum(float(lat_dst[base]) + float(lat_dst[base + 32]));
      if (lane == 0) sums[(size_t)g * p.sums_stride + row] = gs;
    }
  }

  // RoPE on shared k_pe (1 simdgroup handles up to arbitrary qk_rope_dim)
  if (sg == 0) {
    const uint half_r = p.qk_rope_dim >> 1;
    const float pos = float(positions[row]);
    const device bfloat* ps = row_in + p.kv_lora_rank;
    device bfloat* pd = kpe_out + (size_t)row * p.qk_rope_dim;
    for (uint i = lane; i < half_r; i += 32) {
      const float angle = pos * inv_freq[i];
      const float c = cos(angle) * p.rope_mscale;
      const float s = sin(angle) * p.rope_mscale;
      if (p.rope_interleaved != 0) {
        float a = float(ps[2 * i]);
        float b = float(ps[2 * i + 1]);
        if (p.has_bias != 0) {
          a += float(kv_a_bias[p.kv_lora_rank + 2 * i]);
          b += float(kv_a_bias[p.kv_lora_rank + 2 * i + 1]);
        }
        pd[2 * i] = bfloat(a * c - b * s);
        pd[2 * i + 1] = bfloat(b * c + a * s);
      } else {
        float a = float(ps[i]);
        float b = float(ps[i + half_r]);
        if (p.has_bias != 0) {
          a += float(kv_a_bias[p.kv_lora_rank + i]);
          b += float(kv_a_bias[p.kv_lora_rank + i + half_r]);
        }
        pd[i] = bfloat(a * c - b * s);
        pd[i + half_r] = bfloat(b * c + a * s);
      }
    }
  }
}

struct MlaScatterParams {
  uint rows;
  uint num_heads;
  uint qk_nope_dim;
  uint qk_rope_dim;
  uint v_dim;
  uint kv_row_stride;
};

// Scatter expanded kv_b [rows, num_heads, qk_nope + v_dim] + shared k_pe [rows, qk_rope] into KV cache.
// Grid: threadgroups (num_heads, rows, 1) of 32 threads.
kernel void mla_kv_b_scatter(const device bfloat* kv_b [[buffer(0)]],
                             const device bfloat* kpe [[buffer(1)]],
                             const device uint* kv_slots [[buffer(2)]],
                             device bfloat* k_cache [[buffer(3)]],
                             device bfloat* v_cache [[buffer(4)]],
                             constant MlaScatterParams& p [[buffer(5)]],
                             uint2 grp [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint slot = kv_slots[row];
  const uint q_hd = p.qk_nope_dim + p.qk_rope_dim;
  const uint kvb_hd = p.qk_nope_dim + p.v_dim;
  const device bfloat* src = kv_b + (size_t)(row * p.num_heads + head) * kvb_hd;
  const device bfloat* kp = kpe + (size_t)row * p.qk_rope_dim;
  device bfloat* k_dst = k_cache + (size_t)slot * p.kv_row_stride + (size_t)head * q_hd;
  device bfloat* v_dst = v_cache + (size_t)slot * p.kv_row_stride + (size_t)head * p.v_dim;

  for (uint d = lane; d < p.qk_nope_dim; d += 32) k_dst[d] = src[d];
  for (uint d = lane; d < p.qk_rope_dim; d += 32) k_dst[p.qk_nope_dim + d] = kp[d];
  for (uint d = lane; d < p.v_dim; d += 32) v_dst[d] = src[p.qk_nope_dim + d];
}

struct MlaFlashParams {
  uint rows;
  uint num_heads;
  uint qk_dim;
  uint v_dim;
  uint kv_row_stride;
  uint sums_stride;
  uint base_pos;
  uint is_tree;
  float scale;
};

// MLA FlashAttention supporting distinct qk_dim (<= 512) and v_dim (<= 512), causal & tree.
// Grid: threadgroups (num_heads, rows, 1) of 128 threads (4 simdgroups).
kernel void mla_flash_attn(const device bfloat* q_in [[buffer(0)]],
                           const device bfloat* k_cache [[buffer(1)]],
                           const device bfloat* v_cache [[buffer(2)]],
                           const device uint* seq_lens [[buffer(3)]],
                           const device uint4* tree_masks [[buffer(4)]],
                           device bfloat* out [[buffer(5)]],
                           device float* sums [[buffer(6)]],
                           constant MlaFlashParams& p [[buffer(7)]],
                           uint2 grp [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint qk_dim = p.qk_dim;
  const uint v_dim = p.v_dim;
  const uint q_blocks = (qk_dim + 31u) >> 5;
  const uint v_blocks = (v_dim + 31u) >> 5;
  const device bfloat* q_ptr = q_in + (size_t)(row * p.num_heads + head) * qk_dim;

  float q[16];
  float acc[16];
  for (uint b = 0; b < q_blocks; b++) {
    const uint idx = b * 32 + lane;
    q[b] = (idx < qk_dim) ? (float(q_ptr[idx]) * p.scale) : 0.0f;
  }
  for (uint b = 0; b < v_blocks; b++) acc[b] = 0.0f;

  float m_val = -INFINITY;
  float l_val = 0.0f;
  const size_t kh_off = (size_t)head * qk_dim;
  const size_t vh_off = (size_t)head * v_dim;
  const uint total_seq = seq_lens[row];
  const uint prefix_end = (p.is_tree != 0) ? p.base_pos : total_seq;

  for (uint t = sg; t < prefix_end; t += 4) {
    const device bfloat* kp = k_cache + (size_t)t * p.kv_row_stride + kh_off;
    float dot_part = 0.0f;
    for (uint b = 0; b < q_blocks; b++) {
      const uint idx = b * 32 + lane;
      if (idx < qk_dim) dot_part = fma(q[b], float(kp[idx]), dot_part);
    }
    const float score = simd_sum(dot_part);
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    const device bfloat* vp = v_cache + (size_t)t * p.kv_row_stride + vh_off;
    for (uint b = 0; b < v_blocks; b++) {
      const uint idx = b * 32 + lane;
      if (idx < v_dim) acc[b] = fma(acc[b], alpha, prob * float(vp[idx]));
    }
  }

  if (p.is_tree != 0) {
    const uint4 mask = tree_masks[row];
    uint anc_idx = 0;
    for (uint r = 0; r <= row; r++) {
      if ((mask[r >> 5] & (1u << (r & 31))) == 0u) continue;
      if (((p.base_pos + anc_idx) & 3u) == sg) {
        const uint t = p.base_pos + r;
        const device bfloat* kp = k_cache + (size_t)t * p.kv_row_stride + kh_off;
        float dot_part = 0.0f;
        for (uint b = 0; b < q_blocks; b++) {
          const uint idx = b * 32 + lane;
          if (idx < qk_dim) dot_part = fma(q[b], float(kp[idx]), dot_part);
        }
        const float score = simd_sum(dot_part);
        const float new_m = max(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        const float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + (size_t)t * p.kv_row_stride + vh_off;
        for (uint b = 0; b < v_blocks; b++) {
          const uint idx = b * 32 + lane;
          if (idx < v_dim) acc[b] = fma(acc[b], alpha, prob * float(vp[idx]));
        }
      }
      anc_idx++;
    }
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_acc[4][512];

  if (lane == 0) {
    tg_m[sg] = m_val;
    tg_l[sg] = l_val;
  }
  for (uint b = 0; b < v_blocks; b++) {
    const uint idx = b * 32 + lane;
    if (idx < v_dim) tg_acc[sg][idx] = acc[b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;

  const float gm = max(max(tg_m[0], tg_m[1]), max(tg_m[2], tg_m[3]));
  float w[4];
  float gl = 0.0f;
  UNROLL for (uint s = 0; s < 4; s++) {
    w[s] = (tg_l[s] > 0.0f) ? exp(tg_m[s] - gm) : 0.0f;
    gl += tg_l[s] * w[s];
  }
  const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;

  device bfloat* out_ptr = out + (size_t)(row * p.num_heads + head) * v_dim;
  const uint n_g64 = v_dim >> 6;
  for (uint g = 0; g < n_g64; g++) {
    const uint i0 = g * 64 + lane;
    const uint i1 = g * 64 + 32 + lane;
    float o0 = 0.0f, o1 = 0.0f;
    UNROLL for (uint s = 0; s < 4; s++) {
      o0 = fma(tg_acc[s][i0], w[s], o0);
      o1 = fma(tg_acc[s][i1], w[s], o1);
    }
    const bfloat y0 = bfloat(o0 * inv_l);
    const bfloat y1 = bfloat(o1 * inv_l);
    out_ptr[i0] = y0;
    out_ptr[i1] = y1;
    if (p.sums_stride != 0) {
      const float gs = simd_sum(float(y0) + float(y1));
      if (lane == 0) sums[(size_t)(head * n_g64 + g) * p.sums_stride + row] = gs;
    }
  }
  for (uint d = n_g64 * 64 + lane; d < v_dim; d += 32) {
    float o = 0.0f;
    UNROLL for (uint s = 0; s < 4; s++) o = fma(tg_acc[s][d], w[s], o);
    out_ptr[d] = bfloat(o * inv_l);
  }
}
