
struct ForkPrepParams {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint suffix_stream_stride; // stride in bfloat elements between streams' suffix KV buffers
  float eps;
};

// Forked Q/K RMSNorm + partial RoPE + store K/V into per-stream suffix KV buffer.
// Works for both per-stream delta prefill (all rows same stream) and lockstep B-stream decode.
// Grid: threadgroups (num_heads + num_kv_heads, rows) of 32 threads.
kernel void attn_qk_rope_store_forked(const device bfloat* qkv_buf [[buffer(0)]],
                                      const device bfloat* q_norm [[buffer(1)]],
                                      const device bfloat* k_norm [[buffer(2)]],
                                      const device float* inv_freq [[buffer(3)]],
                                      const device uint* positions [[buffer(4)]],
                                      const device uint* suffix_slots [[buffer(5)]],
                                      const device uint* row_streams [[buffer(6)]],
                                      device bfloat* q_out [[buffer(7)]],
                                      device bfloat* k_suffix [[buffer(8)]],
                                      device bfloat* v_suffix [[buffer(9)]],
                                      constant ForkPrepParams& p [[buffer(10)]],
                                      uint2 grp [[threadgroup_position_in_grid]],
                                      ushort lane [[thread_index_in_simdgroup]]) {
  const uint idx = grp.x;
  const uint row = grp.y;
  if (row >= p.rows) return;

  const device bfloat* row_ptr = qkv_buf + (size_t)row * p.qkv_stride;
  const float pos = float(positions[row]);
  const float angle = pos * inv_freq[lane];
  const float c = cos(angle);
  const float s = sin(angle);

  if (idx < p.num_heads) {
    const device bfloat* src = row_ptr + (size_t)idx * (2 * HD);
    float v[8];
    float sq = 0.0f;
    UNROLL for (uint g = 0; g < 4; g++) {
      const float a = float(src[g * 64 + lane]);
      const float b = float(src[g * 64 + 32 + lane]);
      v[g * 2] = a;
      v[g * 2 + 1] = b;
      sq = fma(a, a, fma(b, b, sq));
    }
    const float inv = rsqrt(simd_sum(sq) / float(HD) + p.eps);
    UNROLL for (uint g = 0; g < 4; g++) {
      v[g * 2] = v[g * 2] * inv * float(q_norm[g * 64 + lane]);
      v[g * 2 + 1] = v[g * 2 + 1] * inv * float(q_norm[g * 64 + 32 + lane]);
    }
    const float r0 = v[0] * c - v[1] * s;
    const float r1 = v[1] * c + v[0] * s;
    v[0] = r0;
    v[1] = r1;

    device bfloat* dst = q_out + (size_t)(row * p.num_heads + idx) * HD;
    UNROLL for (uint g = 0; g < 4; g++) {
      dst[g * 64 + lane] = bfloat(v[g * 2]);
      dst[g * 64 + 32 + lane] = bfloat(v[g * 2 + 1]);
    }
    return;
  }

  const uint kh = idx - p.num_heads;
  const uint sid = row_streams[row];
  const uint slot = suffix_slots[row];
  const size_t k_off = (size_t)(2 * p.num_heads) * HD + (size_t)kh * HD;
  const size_t v_off = k_off + (size_t)p.num_kv_heads * HD;
  const device bfloat* k_src = row_ptr + k_off;
  const device bfloat* v_src = row_ptr + v_off;

  float kv[8];
  float sq = 0.0f;
  UNROLL for (uint g = 0; g < 4; g++) {
    const float a = float(k_src[g * 64 + lane]);
    const float b = float(k_src[g * 64 + 32 + lane]);
    kv[g * 2] = a;
    kv[g * 2 + 1] = b;
    sq = fma(a, a, fma(b, b, sq));
  }
  const float inv = rsqrt(simd_sum(sq) / float(HD) + p.eps);
  UNROLL for (uint g = 0; g < 4; g++) {
    kv[g * 2] = kv[g * 2] * inv * float(k_norm[g * 64 + lane]);
    kv[g * 2 + 1] = kv[g * 2 + 1] * inv * float(k_norm[g * 64 + 32 + lane]);
  }
  const float rk0 = kv[0] * c - kv[1] * s;
  const float rk1 = kv[1] * c + kv[0] * s;
  kv[0] = rk0;
  kv[1] = rk1;

  const size_t cache_base = (size_t)sid * p.suffix_stream_stride + (size_t)(slot * p.num_kv_heads + kh) * HD;
  device bfloat* k_dst = k_suffix + cache_base;
  device bfloat* v_dst = v_suffix + cache_base;
  UNROLL for (uint g = 0; g < 4; g++) {
    k_dst[g * 64 + lane] = bfloat(kv[g * 2]);
    k_dst[g * 64 + 32 + lane] = bfloat(kv[g * 2 + 1]);
    v_dst[g * 64 + lane] = v_src[g * 64 + lane];
    v_dst[g * 64 + 32 + lane] = v_src[g * 64 + 32 + lane];
  }
}

struct ForkFlashParams {
  uint rows;
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint sums_stride;
  uint prefix_len;
  uint suffix_stream_stride;
  float scale;
};

// Zero-copy forked Flash GQA: attends to read-only shared prefix KV [0..prefix_len) PLUS
// per-stream suffix KV [0..suffix_lens[row]) with fused sigmoid(gate) + o_proj group sums.
// Grid: threadgroups (num_heads, rows) of 128 threads.
kernel void attn_flash_forked(const device bfloat* q_in [[buffer(0)]],
                              const device bfloat* qkv_buf [[buffer(1)]],
                              const device bfloat* k_prefix [[buffer(2)]],
                              const device bfloat* v_prefix [[buffer(3)]],
                              const device bfloat* k_suffix [[buffer(4)]],
                              const device bfloat* v_suffix [[buffer(5)]],
                              const device uint* suffix_lens [[buffer(6)]],
                              const device uint* row_streams [[buffer(7)]],
                              device bfloat* out [[buffer(8)]],
                              device float* sums [[buffer(9)]],
                              constant ForkFlashParams& p [[buffer(10)]],
                              uint2 grp [[threadgroup_position_in_grid]],
                              ushort sg [[simdgroup_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]]) {
  const uint head = grp.x;
  const uint row = grp.y;
  if (head >= p.num_heads || row >= p.rows) return;

  const uint sid = row_streams[row];
  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const uint s_len = suffix_lens[row];
  const uint total_len = p.prefix_len + s_len;
  const device bfloat* q_ptr = q_in + (size_t)(row * p.num_heads + head) * HD;

  float q[8];
  UNROLL for (uint g = 0; g < 4; g++) {
    q[g * 2] = float(q_ptr[g * 64 + lane]) * p.scale;
    q[g * 2 + 1] = float(q_ptr[g * 64 + 32 + lane]) * p.scale;
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float acc[8];
  UNROLL for (uint i = 0; i < 8; i++) acc[i] = 0.0f;

  const size_t kv_stride = (size_t)p.num_kv_heads * HD;
  const size_t kh_off = (size_t)kv_head * HD;
  const device bfloat* ks_base = k_suffix + (size_t)sid * p.suffix_stream_stride;
  const device bfloat* vs_base = v_suffix + (size_t)sid * p.suffix_stream_stride;

  for (uint t = sg; t < total_len; t += 4) {
    const device bfloat* kp;
    const device bfloat* vp;
    if (t < p.prefix_len) {
      kp = k_prefix + (size_t)t * kv_stride + kh_off;
      vp = v_prefix + (size_t)t * kv_stride + kh_off;
    } else {
      const uint st = t - p.prefix_len;
      kp = ks_base + (size_t)st * kv_stride + kh_off;
      vp = vs_base + (size_t)st * kv_stride + kh_off;
    }
    float dot_part = 0.0f;
    UNROLL for (uint g = 0; g < 4; g++) {
      dot_part = fma(q[g * 2], float(kp[g * 64 + lane]), dot_part);
      dot_part = fma(q[g * 2 + 1], float(kp[g * 64 + 32 + lane]), dot_part);
    }
    const float score = simd_sum(dot_part);
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    UNROLL for (uint g = 0; g < 4; g++) {
      acc[g * 2] = fma(acc[g * 2], alpha, prob * float(vp[g * 64 + lane]));
      acc[g * 2 + 1] = fma(acc[g * 2 + 1], alpha, prob * float(vp[g * 64 + 32 + lane]));
    }
  }

  threadgroup float tg_m[4];
  threadgroup float tg_l[4];
  threadgroup float tg_acc[4][HD];

  if (lane == 0) {
    tg_m[sg] = m_val;
    tg_l[sg] = l_val;
  }
  UNROLL for (uint g = 0; g < 4; g++) {
    tg_acc[sg][g * 64 + lane] = acc[g * 2];
    tg_acc[sg][g * 64 + 32 + lane] = acc[g * 2 + 1];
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

  const device bfloat* gate_ptr = qkv_buf + (size_t)row * p.qkv_stride + (size_t)head * (2 * HD) + HD;
  device bfloat* out_ptr = out + (size_t)(row * p.num_heads + head) * HD;

  UNROLL for (uint g = 0; g < 4; g++) {
    const uint i0 = g * 64 + lane;
    const uint i1 = g * 64 + 32 + lane;
    float o0 = 0.0f, o1 = 0.0f;
    UNROLL for (uint s = 0; s < 4; s++) {
      o0 = fma(tg_acc[s][i0], w[s], o0);
      o1 = fma(tg_acc[s][i1], w[s], o1);
    }
    o0 *= inv_l;
    o1 *= inv_l;
    const float g0 = 1.0f / (1.0f + exp(-float(gate_ptr[i0])));
    const float g1 = 1.0f / (1.0f + exp(-float(gate_ptr[i1])));
    const bfloat y0 = bfloat(o0 * g0);
    const bfloat y1 = bfloat(o1 * g1);
    out_ptr[i0] = y0;
    out_ptr[i1] = y1;
    const float gs = simd_sum(float(y0) + float(y1));
    if (lane == 0) {
      sums[(size_t)(head * 4 + g) * p.sums_stride + row] = gs;
    }
  }
}
