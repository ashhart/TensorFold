
// ============================================================================
// Universal General-HD GQA Attention (head_dim in {64, 96, 128, 192, 256, 512})
// Supports Llama 3.2 (HD=64), Mistral/Mixtral (sliding_window), Qwen3 (QK norm),
// Gemma 2/3/4 (HD=256/512, softcap, sliding window, dual RoPE), and LFM2!
// ============================================================================

struct GenPrepParams {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint head_dim;
  uint rope_dims;
  uint qkv_stride;
  uint has_bias;
  uint has_qk_norm;
  uint use_rope;
  uint has_v_norm;       // Gemma 4 parameter-free V RMSNorm
  uint k_eq_v;           // Gemma 4 global layers: V reads raw K projection
  uint rope_interleaved; // 1 = traditional interleaved pairs (2i, 2i+1) for GLM-4
  float eps;
};

// Grid: threadgroups (num_heads + num_kv_heads, rows) of 32 threads.
kernel void attn_gen_rope_store(const device bfloat* qkv_buf [[buffer(0)]],
                                const device bfloat* qkv_bias [[buffer(1)]],
                                const device bfloat* q_norm [[buffer(2)]],
                                const device bfloat* k_norm [[buffer(3)]],
                                const device float* inv_freq [[buffer(4)]],
                                const device uint* positions [[buffer(5)]],
                                const device uint* kv_slots [[buffer(6)]],
                                device bfloat* q_out [[buffer(7)]],
                                device bfloat* k_cache [[buffer(8)]],
                                device bfloat* v_cache [[buffer(9)]],
                                constant GenPrepParams& p [[buffer(10)]],
                                uint2 grp [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  const uint idx = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;

  const uint hd = p.head_dim;
  const uint half_r = p.rope_dims >> 1;
  const float pos = float(positions[row]);
  const device bfloat* row_ptr = qkv_buf + (size_t)row * p.qkv_stride;

  threadgroup float tg[512];

  if (idx < p.num_heads) {
    const size_t q_off = (size_t)idx * hd;
    const device bfloat* src = row_ptr + q_off;
    float sq = 0.0f;
    for (uint d = lane; d < hd; d += 32) {
      float v = float(src[d]);
      if (p.has_bias != 0) v += float(qkv_bias[q_off + d]);
      tg[d] = v;
      sq = fma(v, v, sq);
    }
    if (p.has_qk_norm != 0) {
      const float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
      for (uint d = lane; d < hd; d += 32) {
        tg[d] = tg[d] * inv * float(q_norm[d]);
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (p.use_rope != 0 && half_r > 0) {
      for (uint i = lane; i < half_r; i += 32) {
        const float angle = pos * inv_freq[i];
        const float c = cos(angle), s = sin(angle);
        if (p.rope_interleaved != 0) {
          const float a = tg[2 * i], b = tg[2 * i + 1];
          tg[2 * i] = a * c - b * s;
          tg[2 * i + 1] = b * c + a * s;
        } else {
          const float a = tg[i], b = tg[i + half_r];
          tg[i] = a * c - b * s;
          tg[i + half_r] = b * c + a * s;
        }
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    device bfloat* dst = q_out + (size_t)(row * p.num_heads + idx) * hd;
    for (uint d = lane; d < hd; d += 32) dst[d] = bfloat(tg[d]);
    return;
  }

  const uint kh = idx - p.num_heads;
  const uint slot = kv_slots[row];
  const size_t k_off = (size_t)p.num_heads * hd + (size_t)kh * hd;
  const size_t v_off = (p.k_eq_v != 0) ? k_off : (k_off + (size_t)p.num_kv_heads * hd);
  const device bfloat* k_src = row_ptr + k_off;
  const device bfloat* v_src = row_ptr + v_off;

  float sq = 0.0f;
  for (uint d = lane; d < hd; d += 32) {
    float v = float(k_src[d]);
    if (p.has_bias != 0) v += float(qkv_bias[k_off + d]);
    tg[d] = v;
    sq = fma(v, v, sq);
  }
  if (p.has_qk_norm != 0) {
    const float inv = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    for (uint d = lane; d < hd; d += 32) {
      tg[d] = tg[d] * inv * float(k_norm[d]);
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);
  if (p.use_rope != 0 && half_r > 0) {
    for (uint i = lane; i < half_r; i += 32) {
      const float angle = pos * inv_freq[i];
      const float c = cos(angle), s = sin(angle);
      if (p.rope_interleaved != 0) {
        const float a = tg[2 * i], b = tg[2 * i + 1];
        tg[2 * i] = a * c - b * s;
        tg[2 * i + 1] = b * c + a * s;
      } else {
        const float a = tg[i], b = tg[i + half_r];
        tg[i] = a * c - b * s;
        tg[i + half_r] = b * c + a * s;
      }
    }
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const size_t cache_base = (size_t)(slot * p.num_kv_heads + kh) * hd;
  device bfloat* k_dst = k_cache + cache_base;
  device bfloat* v_dst = v_cache + cache_base;
  for (uint d = lane; d < hd; d += 32) k_dst[d] = bfloat(tg[d]);

  if (p.has_v_norm != 0) {
    float vsq = 0.0f;
    for (uint d = lane; d < hd; d += 32) {
      float vv = float(v_src[d]);
      if (p.has_bias != 0) vv += float(qkv_bias[v_off + d]);
      tg[d] = vv;
      vsq = fma(vv, vv, vsq);
    }
    const float vinv = rsqrt(simd_sum(vsq) / float(hd) + p.eps);
    for (uint d = lane; d < hd; d += 32) v_dst[d] = bfloat(tg[d] * vinv);
  } else {
    for (uint d = lane; d < hd; d += 32) {
      float vv = float(v_src[d]);
      if (p.has_bias != 0) vv += float(qkv_bias[v_off + d]);
      v_dst[d] = bfloat(vv);
    }
  }
}

struct GenFlashParams {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint head_dim;
  uint sums_stride;
  uint base_pos;
  uint is_tree;
  uint sliding_window;
  float scale;
  float softcap;
};

// Universal General-HD Flash GQA (HD <= 512, sliding window, logit softcap, causal & tree).
// Grid: threadgroups (num_heads, rows) of 128 threads (4 simdgroups).
kernel void attn_gen_flash(const device bfloat* q_in [[buffer(0)]],
                           const device bfloat* k_cache [[buffer(1)]],
                           const device bfloat* v_cache [[buffer(2)]],
                           const device uint* seq_lens [[buffer(3)]],
                           const device uint4* tree_masks [[buffer(4)]],
                           device bfloat* out [[buffer(5)]],
                           device float* sums [[buffer(6)]],
                           constant GenFlashParams& p [[buffer(7)]],
                           uint2 grp [[threadgroup_position_in_grid]],
                           ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint hd = p.head_dim;
  const uint blocks = hd >> 5; // hd / 32 (<= 16)
  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const device bfloat* q_ptr = q_in + (size_t)(row * p.num_heads + head) * hd;

  float q[16];
  float acc[16];
  for (uint b = 0; b < blocks; b++) {
    q[b] = float(q_ptr[b * 32 + lane]) * p.scale;
    acc[b] = 0.0f;
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;
  const size_t kv_stride = (size_t)p.num_kv_heads * hd;
  const size_t kh_off = (size_t)kv_head * hd;
  const uint total_seq = seq_lens[row];
  const uint prefix_end = (p.is_tree != 0) ? p.base_pos : total_seq;
  const uint sw_start = (p.sliding_window != 0 && total_seq > p.sliding_window) ? (total_seq - p.sliding_window) : 0u;
  uint t_first = sg;
  if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

  for (uint t = t_first; t < prefix_end; t += 4) {
    const device bfloat* kp = k_cache + (size_t)t * kv_stride + kh_off;
    float dot_part = 0.0f;
    for (uint b = 0; b < blocks; b++) dot_part = fma(q[b], float(kp[b * 32 + lane]), dot_part);
    float score = simd_sum(dot_part);
    if (p.softcap > 0.0f) score = p.softcap * tanh(clamp(score / p.softcap, -15.0f, 15.0f));
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    const device bfloat* vp = v_cache + (size_t)t * kv_stride + kh_off;
    for (uint b = 0; b < blocks; b++) acc[b] = fma(acc[b], alpha, prob * float(vp[b * 32 + lane]));
  }

  if (p.is_tree != 0) {
    const uint4 mask = tree_masks[row];
    uint anc_idx = 0;
    for (uint r = 0; r <= row; r++) {
      if ((mask[r >> 5] & (1u << (r & 31))) == 0u) continue;
      if (((p.base_pos + anc_idx) & 3u) == sg) {
        const uint t = p.base_pos + r;
        const device bfloat* kp = k_cache + (size_t)t * kv_stride + kh_off;
        float dot_part = 0.0f;
        for (uint b = 0; b < blocks; b++) dot_part = fma(q[b], float(kp[b * 32 + lane]), dot_part);
        float score = simd_sum(dot_part);
        if (p.softcap > 0.0f) score = p.softcap * tanh(clamp(score / p.softcap, -15.0f, 15.0f));
        const float new_m = max(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        const float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + (size_t)t * kv_stride + kh_off;
        for (uint b = 0; b < blocks; b++) acc[b] = fma(acc[b], alpha, prob * float(vp[b * 32 + lane]));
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
  for (uint b = 0; b < blocks; b++) tg_acc[sg][b * 32 + lane] = acc[b];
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

  device bfloat* out_ptr = out + (size_t)(row * p.num_heads + head) * hd;
  const uint n_g64 = hd >> 6;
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
  // Handle tail if hd is not a multiple of 64 (e.g. hd=96)
  for (uint d = n_g64 * 64 + lane; d < hd; d += 32) {
    float o = 0.0f;
    UNROLL for (uint s = 0; s < 4; s++) o = fma(tg_acc[s][d], w[s], o);
    out_ptr[d] = bfloat(o * inv_l);
  }
}
