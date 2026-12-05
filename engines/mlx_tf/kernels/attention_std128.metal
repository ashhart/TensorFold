
// ============================================================================
// Standard Dense Transformer GQA kernels (head_dim = 128, full split-half RoPE,
// optional QKV bias, no Q/K norm, no output gate) — Qwen2 / Qwen2.5 / Llama.
// ============================================================================

struct Std128PrepParams {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint has_bias;
  uint use_rope;
  uint has_qk_norm;
  float eps;
};

// Grid: threadgroups (num_heads + num_kv_heads, rows) of 32 threads.
kernel void attn_std128_rope_store(const device bfloat* qkv_buf [[buffer(0)]],
                                   const device bfloat* qkv_bias [[buffer(1)]],
                                   const device float* inv_freq [[buffer(2)]],
                                   const device uint* positions [[buffer(3)]],
                                   const device uint* kv_slots [[buffer(4)]],
                                   device bfloat* q_out [[buffer(5)]],
                                   device bfloat* k_cache [[buffer(6)]],
                                   device bfloat* v_cache [[buffer(7)]],
                                   constant Std128PrepParams& p [[buffer(8)]],
                                   const device bfloat* q_norm [[buffer(9)]],
                                   const device bfloat* k_norm [[buffer(10)]],
                                   uint2 grp [[threadgroup_position_in_grid]],
                                   ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint H128 = 128;
  const uint idx = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;

  const device bfloat* row_ptr = qkv_buf + (size_t)row * p.qkv_stride;
  float c0 = 1.0f, s0 = 0.0f, c1 = 1.0f, s1 = 0.0f;
  if (p.use_rope != 0) {
    const float pos = float(positions[row]);
    const float a0 = pos * inv_freq[lane];
    const float a1 = pos * inv_freq[lane + 32];
    c0 = cos(a0);
    s0 = sin(a0);
    c1 = cos(a1);
    s1 = sin(a1);
  }

  if (idx < p.num_heads) {
    const size_t q_off = (size_t)idx * H128;
    const device bfloat* src = row_ptr + q_off;
    float x0 = float(src[lane]);
    float x1 = float(src[lane + 32]);
    float x2 = float(src[lane + 64]);
    float x3 = float(src[lane + 96]);
    if (p.has_bias != 0) {
      const device bfloat* bs = qkv_bias + q_off;
      x0 += float(bs[lane]);
      x1 += float(bs[lane + 32]);
      x2 += float(bs[lane + 64]);
      x3 += float(bs[lane + 96]);
    }
    if (p.has_qk_norm != 0) {
      const float sq = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
      const float inv = rsqrt(simd_sum(sq) / float(H128) + p.eps);
      x0 = x0 * inv * float(q_norm[lane]);
      x1 = x1 * inv * float(q_norm[lane + 32]);
      x2 = x2 * inv * float(q_norm[lane + 64]);
      x3 = x3 * inv * float(q_norm[lane + 96]);
    }
    device bfloat* dst = q_out + (size_t)(row * p.num_heads + idx) * H128;
    dst[lane] = bfloat(x0 * c0 - x2 * s0);
    dst[lane + 64] = bfloat(x2 * c0 + x0 * s0);
    dst[lane + 32] = bfloat(x1 * c1 - x3 * s1);
    dst[lane + 96] = bfloat(x3 * c1 + x1 * s1);
    return;
  }

  const uint kh = idx - p.num_heads;
  const uint slot = kv_slots[row];
  const size_t k_off = (size_t)p.num_heads * H128 + (size_t)kh * H128;
  const size_t v_off = k_off + (size_t)p.num_kv_heads * H128;
  const device bfloat* k_src = row_ptr + k_off;
  const device bfloat* v_src = row_ptr + v_off;

  float k0 = float(k_src[lane]);
  float k1 = float(k_src[lane + 32]);
  float k2 = float(k_src[lane + 64]);
  float k3 = float(k_src[lane + 96]);
  float v0 = float(v_src[lane]);
  float v1 = float(v_src[lane + 32]);
  float v2 = float(v_src[lane + 64]);
  float v3 = float(v_src[lane + 96]);
  if (p.has_bias != 0) {
    const device bfloat* kb = qkv_bias + k_off;
    const device bfloat* vb = qkv_bias + v_off;
    k0 += float(kb[lane]);
    k1 += float(kb[lane + 32]);
    k2 += float(kb[lane + 64]);
    k3 += float(kb[lane + 96]);
    v0 += float(vb[lane]);
    v1 += float(vb[lane + 32]);
    v2 += float(vb[lane + 64]);
    v3 += float(vb[lane + 96]);
  }
  if (p.has_qk_norm != 0) {
    const float sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3)));
    const float inv = rsqrt(simd_sum(sq) / float(H128) + p.eps);
    k0 = k0 * inv * float(k_norm[lane]);
    k1 = k1 * inv * float(k_norm[lane + 32]);
    k2 = k2 * inv * float(k_norm[lane + 64]);
    k3 = k3 * inv * float(k_norm[lane + 96]);
  }

  const size_t cache_base = (size_t)(slot * p.num_kv_heads + kh) * H128;
  device bfloat* k_dst = k_cache + cache_base;
  device bfloat* v_dst = v_cache + cache_base;
  k_dst[lane] = bfloat(k0 * c0 - k2 * s0);
  k_dst[lane + 64] = bfloat(k2 * c0 + k0 * s0);
  k_dst[lane + 32] = bfloat(k1 * c1 - k3 * s1);
  k_dst[lane + 96] = bfloat(k3 * c1 + k1 * s1);
  v_dst[lane] = bfloat(v0);
  v_dst[lane + 32] = bfloat(v1);
  v_dst[lane + 64] = bfloat(v2);
  v_dst[lane + 96] = bfloat(v3);
}

// Fused HD=128 Flash GQA + o_proj group sums (supports causal chain + bit-exact tree).
// Grid: threadgroups (num_heads, rows) of 128 threads (4 simdgroups).
kernel void attn_std128_flash(const device bfloat* q_in [[buffer(0)]],
                              const device bfloat* k_cache [[buffer(1)]],
                              const device bfloat* v_cache [[buffer(2)]],
                              const device uint* seq_lens [[buffer(3)]],
                              const device uint4* tree_masks [[buffer(4)]],
                              device bfloat* out [[buffer(5)]],
                              device float* sums [[buffer(6)]],
                              constant AttnFlashParams& p [[buffer(7)]],
                              uint2 grp [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint H128 = 128;
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const device bfloat* q_ptr = q_in + (size_t)(row * p.num_heads + head) * H128;

  const float q0 = float(q_ptr[lane]) * p.scale;
  const float q1 = float(q_ptr[32 + lane]) * p.scale;
  const float q2 = float(q_ptr[64 + lane]) * p.scale;
  const float q3 = float(q_ptr[96 + lane]) * p.scale;

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

  const size_t kv_stride = (size_t)p.num_kv_heads * H128;
  const size_t kh_off = (size_t)kv_head * H128;
  const uint total_seq = seq_lens[row];
  const uint prefix_end = (p.is_tree != 0) ? p.base_pos : total_seq;
  const uint sw_start = (p.sliding_window != 0 && total_seq > p.sliding_window) ? (total_seq - p.sliding_window) : 0u;
  uint t_first = sg;
  if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

  for (uint t = t_first; t < prefix_end; t += 4) {
    const device bfloat* kp = k_cache + (size_t)t * kv_stride + kh_off;
    const float dot_part = fma(q0, float(kp[lane]), fma(q1, float(kp[32 + lane]), fma(q2, float(kp[64 + lane]), q3 * float(kp[96 + lane]))));
    const float score = simd_sum(dot_part);
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    const device bfloat* vp = v_cache + (size_t)t * kv_stride + kh_off;
    a0 = fma(a0, alpha, prob * float(vp[lane]));
    a1 = fma(a1, alpha, prob * float(vp[32 + lane]));
    a2 = fma(a2, alpha, prob * float(vp[64 + lane]));
    a3 = fma(a3, alpha, prob * float(vp[96 + lane]));
  }

  if (p.is_tree != 0) {
    const uint4 mask = tree_masks[row];
    uint anc_idx = 0;
    for (uint r = 0; r <= row; r++) {
      if ((mask[r >> 5] & (1u << (r & 31))) == 0u) continue;
      if (((p.base_pos + anc_idx) & 3u) == sg) {
        const uint t = p.base_pos + r;
        const device bfloat* kp = k_cache + (size_t)t * kv_stride + kh_off;
        const float dot_part = fma(q0, float(kp[lane]), fma(q1, float(kp[32 + lane]), fma(q2, float(kp[64 + lane]), q3 * float(kp[96 + lane]))));
        const float score = simd_sum(dot_part);
        const float new_m = max(m_val, score);
        const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
        const float prob = exp(score - new_m);
        l_val = fma(l_val, alpha, prob);
        m_val = new_m;

        const device bfloat* vp = v_cache + (size_t)t * kv_stride + kh_off;
        a0 = fma(a0, alpha, prob * float(vp[lane]));
        a1 = fma(a1, alpha, prob * float(vp[32 + lane]));
        a2 = fma(a2, alpha, prob * float(vp[64 + lane]));
        a3 = fma(a3, alpha, prob * float(vp[96 + lane]));
      }
      anc_idx++;
    }
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_acc[4][H128];

  if (lane == 0) {
    tg_m[sg] = m_val;
    tg_l[sg] = l_val;
  }
  tg_acc[sg][lane] = a0;
  tg_acc[sg][32 + lane] = a1;
  tg_acc[sg][64 + lane] = a2;
  tg_acc[sg][96 + lane] = a3;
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

  device bfloat* out_ptr = out + (size_t)(row * p.num_heads + head) * H128;
  UNROLL for (uint g = 0; g < 2; g++) {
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
      if (lane == 0) {
        sums[(size_t)(head * 2 + g) * p.sums_stride + row] = gs;
      }
    }
  }
}

struct Std128Decode1Params {
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint has_bias;
  uint use_rope;
  uint pos;
  float scale;
  uint has_qk_norm;
  uint sliding_window;
  float eps;
};

// Super-fused single-token HD=128 GQA decode: Bias + optional Q/K norm + RoPE + KV-cache store + Flash GQA in ONE dispatch!
// Eliminates attn_std128_rope_store, global barrier, and attn_q_buf round-trip on every layer.
// Grid: threadgroups (num_heads, 1, 1) of 128 threads (4 simdgroups).
kernel void attn_std128_decode_1(const device bfloat* qkv_buf [[buffer(0)]],
                                 const device bfloat* qkv_bias [[buffer(1)]],
                                 const device float* inv_freq [[buffer(2)]],
                                 device bfloat* k_cache [[buffer(3)]],
                                 device bfloat* v_cache [[buffer(4)]],
                                 device bfloat* out [[buffer(5)]],
                                 constant Std128Decode1Params& p [[buffer(6)]],
                                 const device bfloat* q_norm [[buffer(7)]],
                                 const device bfloat* k_norm [[buffer(8)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint H128 = 128;
  if (head >= p.num_heads) return;

  const uint gqa = p.num_heads / p.num_kv_heads;
  const uint kv_head = head / gqa;
  const bool write_kv = (head % gqa) == 0;
  const uint pos = p.pos;

  threadgroup float tg_q[H128];
  threadgroup bfloat tg_k_new[H128];
  threadgroup bfloat tg_v_new[H128];

  if (sg < 2) {
    float c0 = 1.0f, s0 = 0.0f, c1 = 1.0f, s1 = 0.0f;
    if (p.use_rope != 0) {
      const float fpos = float(pos);
      const float a0 = fpos * inv_freq[lane];
      const float a1 = fpos * inv_freq[lane + 32];
      c0 = cos(a0); s0 = sin(a0);
      c1 = cos(a1); s1 = sin(a1);
    }
    if (sg == 0) {
      const size_t q_off = (size_t)head * H128;
      const device bfloat* src = qkv_buf + q_off;
      float x0 = float(src[lane]);
      float x1 = float(src[lane + 32]);
      float x2 = float(src[lane + 64]);
      float x3 = float(src[lane + 96]);
      if (p.has_bias != 0) {
        const device bfloat* bs = qkv_bias + q_off;
        x0 += float(bs[lane]);
        x1 += float(bs[lane + 32]);
        x2 += float(bs[lane + 64]);
        x3 += float(bs[lane + 96]);
      }
      if (p.has_qk_norm != 0) {
        const float sq = fma(x0, x0, fma(x1, x1, fma(x2, x2, x3 * x3)));
        const float inv = rsqrt(simd_sum(sq) / float(H128) + p.eps);
        x0 = x0 * inv * float(q_norm[lane]);
        x1 = x1 * inv * float(q_norm[lane + 32]);
        x2 = x2 * inv * float(q_norm[lane + 64]);
        x3 = x3 * inv * float(q_norm[lane + 96]);
      }
      tg_q[lane] = float(bfloat(x0 * c0 - x2 * s0)) * p.scale;
      tg_q[lane + 64] = float(bfloat(x2 * c0 + x0 * s0)) * p.scale;
      tg_q[lane + 32] = float(bfloat(x1 * c1 - x3 * s1)) * p.scale;
      tg_q[lane + 96] = float(bfloat(x3 * c1 + x1 * s1)) * p.scale;
    } else {
      const size_t k_off = (size_t)p.num_heads * H128 + (size_t)kv_head * H128;
      const size_t v_off = k_off + (size_t)p.num_kv_heads * H128;
      const device bfloat* k_src = qkv_buf + k_off;
      const device bfloat* v_src = qkv_buf + v_off;
      float k0 = float(k_src[lane]);
      float k1 = float(k_src[lane + 32]);
      float k2 = float(k_src[lane + 64]);
      float k3 = float(k_src[lane + 96]);
      float v0 = float(v_src[lane]);
      float v1 = float(v_src[lane + 32]);
      float v2 = float(v_src[lane + 64]);
      float v3 = float(v_src[lane + 96]);
      if (p.has_bias != 0) {
        const device bfloat* kb = qkv_bias + k_off;
        const device bfloat* vb = qkv_bias + v_off;
        k0 += float(kb[lane]); k1 += float(kb[lane + 32]);
        k2 += float(kb[lane + 64]); k3 += float(kb[lane + 96]);
        v0 += float(vb[lane]); v1 += float(vb[lane + 32]);
        v2 += float(vb[lane + 64]); v3 += float(vb[lane + 96]);
      }
      if (p.has_qk_norm != 0) {
        const float sq = fma(k0, k0, fma(k1, k1, fma(k2, k2, k3 * k3)));
        const float inv = rsqrt(simd_sum(sq) / float(H128) + p.eps);
        k0 = k0 * inv * float(k_norm[lane]);
        k1 = k1 * inv * float(k_norm[lane + 32]);
        k2 = k2 * inv * float(k_norm[lane + 64]);
        k3 = k3 * inv * float(k_norm[lane + 96]);
      }
      const bfloat bk0 = bfloat(k0 * c0 - k2 * s0);
      const bfloat bk2 = bfloat(k2 * c0 + k0 * s0);
      const bfloat bk1 = bfloat(k1 * c1 - k3 * s1);
      const bfloat bk3 = bfloat(k3 * c1 + k1 * s1);
      const bfloat bv0 = bfloat(v0);
      const bfloat bv1 = bfloat(v1);
      const bfloat bv2 = bfloat(v2);
      const bfloat bv3 = bfloat(v3);

      tg_k_new[lane] = bk0; tg_k_new[lane + 32] = bk1;
      tg_k_new[lane + 64] = bk2; tg_k_new[lane + 96] = bk3;
      tg_v_new[lane] = bv0; tg_v_new[lane + 32] = bv1;
      tg_v_new[lane + 64] = bv2; tg_v_new[lane + 96] = bv3;

      if (write_kv) {
        const size_t cache_base = (size_t)(pos * p.num_kv_heads + kv_head) * H128;
        device bfloat* k_dst = k_cache + cache_base;
        device bfloat* v_dst = v_cache + cache_base;
        k_dst[lane] = bk0; k_dst[lane + 32] = bk1;
        k_dst[lane + 64] = bk2; k_dst[lane + 96] = bk3;
        v_dst[lane] = bv0; v_dst[lane + 32] = bv1;
        v_dst[lane + 64] = bv2; v_dst[lane + 96] = bv3;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const float4 qv = *(const threadgroup float4*)(&tg_q[lane * 4]);

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float4 acc4 = float4(0.0f);

  const size_t kv_stride = (size_t)p.num_kv_heads * H128;
  const size_t kh_off = (size_t)kv_head * H128 + (size_t)lane * 4;
  const uint sw_start = (p.sliding_window != 0 && (pos + 1u) > p.sliding_window) ? (pos + 1u - p.sliding_window) : 0u;
  uint t_first = sg;
  if (t_first < sw_start) t_first += ((sw_start - t_first + 3u) & ~3u);

  for (uint t = t_first; t < pos; t += 4) {
    const float4 kv = float4(*(const device vec<bfloat, 4>*)(k_cache + (size_t)t * kv_stride + kh_off));
    const float score = simd_sum(dot(qv, kv));
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    const float4 vv = float4(*(const device vec<bfloat, 4>*)(v_cache + (size_t)t * kv_stride + kh_off));
    acc4 = fma(acc4, float4(alpha), vv * prob);
  }

  // Handle newly appended token at t == pos directly from TG memory (bit-exact sg assignment!)
  if ((pos & 3u) == sg) {
    const float4 kv = float4(*(const threadgroup vec<bfloat, 4>*)(&tg_k_new[lane * 4]));
    const float score = simd_sum(dot(qv, kv));
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    const float4 vv = float4(*(const threadgroup vec<bfloat, 4>*)(&tg_v_new[lane * 4]));
    acc4 = fma(acc4, float4(alpha), vv * prob);
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_acc[4][H128];

  if (lane == 0) {
    tg_m[sg] = m_val;
    tg_l[sg] = l_val;
  }
  *(threadgroup float4*)(&tg_acc[sg][lane * 4]) = acc4;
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

  float4 o4 = float4(0.0f);
  UNROLL for (uint s = 0; s < 4; s++) {
    o4 = fma(*(const threadgroup float4*)(&tg_acc[s][lane * 4]), float4(w[s]), o4);
  }
  *(device vec<bfloat, 4>*)(out + (size_t)head * H128 + lane * 4) = vec<bfloat, 4>(o4 * inv_l);
}
