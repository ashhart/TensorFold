
struct Qwen35Decode1Params {
  uint num_heads;
  uint num_kv_heads;
  uint qkv_stride;
  uint pos;
  float eps;
  float scale;
};

// Super-fused single-token Qwen3.5/3.8 HD=256 GQA decode: Q/K RMSNorm + partial RoPE +
// KV-cache store + Flash GQA + sigmoid(gate) in ONE dispatch!
// Grid: threadgroups (num_heads, 1, 1) of 128 threads (4 simdgroups).
kernel void attn_qwen35_decode_1(const device bfloat* qkv_buf [[buffer(0)]],
                                 const device bfloat* q_norm [[buffer(1)]],
                                 const device bfloat* k_norm [[buffer(2)]],
                                 const device float* inv_freq [[buffer(3)]],
                                 device bfloat* k_cache [[buffer(4)]],
                                 device bfloat* v_cache [[buffer(5)]],
                                 device bfloat* out [[buffer(6)]],
                                 constant Qwen35Decode1Params& p [[buffer(7)]],
                                 uint head [[threadgroup_position_in_grid]],
                                 ushort sg [[simdgroup_index_in_threadgroup]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
  if (head >= p.num_heads) return;

  const uint gqa = p.num_heads / p.num_kv_heads;
  const uint kv_head = head / gqa;
  const bool write_kv = (head % gqa) == 0;
  const uint pos = p.pos;

  threadgroup float tg_q[HD];
  threadgroup bfloat tg_k_new[HD];
  threadgroup bfloat tg_v_new[HD];

  if (sg < 2) {
    const float angle = float(pos) * inv_freq[lane];
    const float c = cos(angle);
    const float s = sin(angle);

    if (sg == 0) {
      const device bfloat* src = qkv_buf + (size_t)head * (2 * HD);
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
      UNROLL for (uint g = 0; g < 4; g++) {
        tg_q[g * 64 + lane] = float(bfloat(v[g * 2])) * p.scale;
        tg_q[g * 64 + 32 + lane] = float(bfloat(v[g * 2 + 1])) * p.scale;
      }
    } else {
      const size_t k_off = (size_t)(2 * p.num_heads) * HD + (size_t)kv_head * HD;
      const size_t v_off = k_off + (size_t)p.num_kv_heads * HD;
      const device bfloat* k_src = qkv_buf + k_off;
      const device bfloat* v_src = qkv_buf + v_off;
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

      const size_t cache_base = (size_t)(pos * p.num_kv_heads + kv_head) * HD;
      device bfloat* k_dst = k_cache + cache_base;
      device bfloat* v_dst = v_cache + cache_base;
      UNROLL for (uint g = 0; g < 4; g++) {
        const uint i0 = g * 64 + lane;
        const uint i1 = g * 64 + 32 + lane;
        const bfloat bk0 = bfloat(kv[g * 2]);
        const bfloat bk1 = bfloat(kv[g * 2 + 1]);
        const bfloat bv0 = v_src[i0];
        const bfloat bv1 = v_src[i1];
        tg_k_new[i0] = bk0; tg_k_new[i1] = bk1;
        tg_v_new[i0] = bv0; tg_v_new[i1] = bv1;
        if (write_kv) {
          k_dst[i0] = bk0; k_dst[i1] = bk1;
          v_dst[i0] = bv0; v_dst[i1] = bv1;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float q[8];
  UNROLL for (uint g = 0; g < 4; g++) {
    q[g * 2] = tg_q[g * 64 + lane];
    q[g * 2 + 1] = tg_q[g * 64 + 32 + lane];
  }

  float m_val = -INFINITY;
  float l_val = 0.0f;
  float acc[8];
  UNROLL for (uint i = 0; i < 8; i++) acc[i] = 0.0f;

  const size_t kv_stride = (size_t)p.num_kv_heads * HD;
  const size_t kh_off = (size_t)kv_head * HD;

  for (uint t = sg; t < pos; t += 4) {
    const device bfloat* kp = k_cache + (size_t)t * kv_stride + kh_off;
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

    const device bfloat* vp = v_cache + (size_t)t * kv_stride + kh_off;
    UNROLL for (uint g = 0; g < 4; g++) {
      acc[g * 2] = fma(acc[g * 2], alpha, prob * float(vp[g * 64 + lane]));
      acc[g * 2 + 1] = fma(acc[g * 2 + 1], alpha, prob * float(vp[g * 64 + 32 + lane]));
    }
  }

  if ((pos & 3u) == sg) {
    float dot_part = 0.0f;
    UNROLL for (uint g = 0; g < 4; g++) {
      dot_part = fma(q[g * 2], float(tg_k_new[g * 64 + lane]), dot_part);
      dot_part = fma(q[g * 2 + 1], float(tg_k_new[g * 64 + 32 + lane]), dot_part);
    }
    const float score = simd_sum(dot_part);
    const float new_m = max(m_val, score);
    const float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
    const float prob = exp(score - new_m);
    l_val = fma(l_val, alpha, prob);
    m_val = new_m;

    UNROLL for (uint g = 0; g < 4; g++) {
      acc[g * 2] = fma(acc[g * 2], alpha, prob * float(tg_v_new[g * 64 + lane]));
      acc[g * 2 + 1] = fma(acc[g * 2 + 1], alpha, prob * float(tg_v_new[g * 64 + 32 + lane]));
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

  const device bfloat* gate_ptr = qkv_buf + (size_t)head * (2 * HD) + HD;
  device bfloat* out_ptr = out + (size_t)head * HD;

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
    out_ptr[i0] = bfloat(o0 * g0);
    out_ptr[i1] = bfloat(o1 * g1);
  }
}

// Tiled FlashAttention-2 Prefill for HD=128 (works on all M1-M5 via simdgroup_float8x8!).
// 16x K/V cache reuse across BQ=16 query rows per hardware 8x8 matmul tile + fused o_proj group sums.
// Grid: threadgroups ((rows + 15) / 16, num_heads, 1) of 64 threads (2 simdgroups).
kernel void attn_std128_prefill(const device bfloat* q_in [[buffer(0)]],
                                const device bfloat* k_cache [[buffer(1)]],
                                const device bfloat* v_cache [[buffer(2)]],
                                const device uint* seq_lens [[buffer(3)]],
                                device bfloat* out [[buffer(4)]],
                                device float* sums [[buffer(5)]],
                                constant AttnFlashParams& p [[buffer(6)]],
                                uint2 grp [[threadgroup_position_in_grid]],
                                ushort sg [[simdgroup_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]]) {
  constexpr uint H128 = 128;
  const uint q_tile = grp.x * 16;
  const uint head = grp.y;
  if (q_tile >= p.rows || head >= p.num_heads) return;

  const uint tid = sg * 32 + lane; // 0..63
  const uint kv_head = head / (p.num_heads / p.num_kv_heads);
  const size_t kv_stride = (size_t)p.num_kv_heads * H128;
  const size_t kh_off = (size_t)kv_head * H128;

  threadgroup float tg_q[16][H128];
  threadgroup float tg_kv[16][H128];
  threadgroup float tg_o[16][H128];
  threadgroup float tg_s[2][8][16];
  threadgroup float tg_pv[2][8][32];
  threadgroup float tg_alpha[2][8];
  threadgroup float tg_inv_l[2][8];

  // Vectorized bfloat4 staging of Q[q_tile .. q_tile+15, 0..127] (pre-scaled by p.scale) and zero O.
  // 64 threads x 4 elements = 256 elements = 2 full rows per iteration (8 iterations for 16 rows).
  const uint v_row = tid >> 5;           // 0 or 1
  const uint v_col = (tid & 31u) * 4;    // 0, 4, 8, ..., 124
  UNROLL for (uint r0 = 0; r0 < 16; r0 += 2) {
    const uint r = r0 + v_row;
    const uint qr = q_tile + r;
    float4 qv = float4(0.0f);
    if (qr < p.rows) {
      const device vec<bfloat, 4>* qp = (const device vec<bfloat, 4>*)(q_in + (size_t)(qr * p.num_heads + head) * H128 + v_col);
      qv = float4(*qp) * p.scale;
    }
    *(threadgroup float4*)(&tg_q[r][v_col]) = qv;
    *(threadgroup float4*)(&tg_o[r][v_col]) = float4(0.0f);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint last_q = min(p.rows - 1, q_tile + 15);
  const uint max_kv = seq_lens[last_q];

  const uint r_loc = lane >> 2;         // 0..7 row within this simdgroup
  const uint c_base = (lane & 3u) * 4;  // 0, 4, 8, 12 for softmax
  const uint c8 = (lane & 3u) * 8;      // 0, 8, 16, 24 for 8x32 PV accumulate
  const uint my_qr = q_tile + sg * 8 + r_loc;
  const uint my_seq_len = (my_qr < p.rows) ? seq_lens[my_qr] : 0u;

  float m_val = -INFINITY;
  float l_val = 0.0f;

  for (uint k0 = 0; k0 < max_kv; k0 += 16) {
    // 1. Vectorized bfloat4 load of K tile [k0 .. k0+15, 0..127]
    UNROLL for (uint kr0 = 0; kr0 < 16; kr0 += 2) {
      const uint kr = kr0 + v_row;
      const uint kp_idx = k0 + kr;
      float4 kv = float4(0.0f);
      if (kp_idx < max_kv) {
        const device vec<bfloat, 4>* kp = (const device vec<bfloat, 4>*)(k_cache + (size_t)kp_idx * kv_stride + kh_off + v_col);
        kv = float4(*kp);
      }
      *(threadgroup float4*)(&tg_kv[kr][v_col]) = kv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. S[8, 16] = Q[sg*8..+7, 0..127] @ K[0..15, 0..127]^T
    simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    UNROLL for (uint d = 0; d < H128; d += 8) {
      simdgroup_float8x8 qm, km0, km1;
      simdgroup_load(qm, &tg_q[sg * 8][d], H128);
      simdgroup_load(km0, &tg_kv[0][d], H128, ulong2(0), true);
      simdgroup_load(km1, &tg_kv[8][d], H128, ulong2(0), true);
      simdgroup_multiply_accumulate(s0, qm, km0, s0);
      simdgroup_multiply_accumulate(s1, qm, km1, s1);
    }
    simdgroup_store(s0, &tg_s[sg][0][0], 16);
    simdgroup_store(s1, &tg_s[sg][0][8], 16);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Causal online softmax over 16 keys
    float sc[4];
    float loc_max = -INFINITY;
    UNROLL for (uint j = 0; j < 4; j++) {
      const uint k_pos = k0 + c_base + j;
      const float v = (k_pos < my_seq_len) ? tg_s[sg][r_loc][c_base + j] : -INFINITY;
      sc[j] = v;
      loc_max = max(loc_max, v);
    }
    loc_max = max(loc_max, simd_shuffle_xor(loc_max, 1));
    loc_max = max(loc_max, simd_shuffle_xor(loc_max, 2));

    float alpha = 1.0f;
    if (loc_max > -INFINITY) {
      const float new_m = max(m_val, loc_max);
      alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - new_m);
      float loc_sum = 0.0f;
      UNROLL for (uint j = 0; j < 4; j++) {
        const float pr = (sc[j] > -INFINITY) ? exp(sc[j] - new_m) : 0.0f;
        tg_s[sg][r_loc][c_base + j] = pr;
        loc_sum += pr;
      }
      loc_sum += simd_shuffle_xor(loc_sum, 1);
      loc_sum += simd_shuffle_xor(loc_sum, 2);
      l_val = fma(l_val, alpha, loc_sum);
      m_val = new_m;
    } else {
      UNROLL for (uint j = 0; j < 4; j++) tg_s[sg][r_loc][c_base + j] = 0.0f;
    }
    if ((lane & 3u) == 0) tg_alpha[sg][r_loc] = alpha;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Vectorized bfloat4 load of V tile [k0 .. k0+15, 0..127]
    UNROLL for (uint kr0 = 0; kr0 < 16; kr0 += 2) {
      const uint kr = kr0 + v_row;
      const uint vp_idx = k0 + kr;
      float4 vv = float4(0.0f);
      if (vp_idx < max_kv) {
        const device vec<bfloat, 4>* vp = (const device vec<bfloat, 4>*)(v_cache + (size_t)vp_idx * kv_stride + kh_off + v_col);
        vv = float4(*vp);
      }
      *(threadgroup float4*)(&tg_kv[kr][v_col]) = vv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. O = alpha * O + P[8, 16] @ V[16, 128] (batched 32 cols at a time -> 4x fewer barriers!)
    simdgroup_float8x8 p0, p1;
    simdgroup_load(p0, &tg_s[sg][0][0], 16);
    simdgroup_load(p1, &tg_s[sg][0][8], 16);
    const float4 my_alpha4 = float4(tg_alpha[sg][r_loc]);
    UNROLL for (uint d = 0; d < H128; d += 32) {
      UNROLL for (uint sub = 0; sub < 4; sub++) {
        simdgroup_float8x8 vm0, vm1;
        simdgroup_load(vm0, &tg_kv[0][d + sub * 8], H128);
        simdgroup_load(vm1, &tg_kv[8][d + sub * 8], H128);
        simdgroup_float8x8 pv = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_multiply_accumulate(pv, p0, vm0, pv);
        simdgroup_multiply_accumulate(pv, p1, vm1, pv);
        simdgroup_store(pv, &tg_pv[sg][0][sub * 8], 32);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      threadgroup float4* o_dst = (threadgroup float4*)(&tg_o[sg * 8 + r_loc][d + c8]);
      const threadgroup float4* pv_src = (const threadgroup float4*)(&tg_pv[sg][r_loc][c8]);
      o_dst[0] = fma(o_dst[0], my_alpha4, pv_src[0]);
      o_dst[1] = fma(o_dst[1], my_alpha4, pv_src[1]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  // 6. Epilogue: normalize by inv_l, store bfloat out, compute o_proj group-64 sums.
  if ((lane & 3u) == 0) {
    tg_inv_l[sg][r_loc] = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  for (uint rr = 0; rr < 8; rr++) {
    const uint qr = q_tile + sg * 8 + rr;
    if (qr >= p.rows) break;
    const float inv_l = tg_inv_l[sg][rr];
    device bfloat* out_ptr = out + (size_t)(qr * p.num_heads + head) * H128;
    UNROLL for (uint g = 0; g < 2; g++) {
      const uint i0 = g * 64 + lane;
      const uint i1 = g * 64 + 32 + lane;
      const bfloat y0 = bfloat(tg_o[sg * 8 + rr][i0] * inv_l);
      const bfloat y1 = bfloat(tg_o[sg * 8 + rr][i1] * inv_l);
      out_ptr[i0] = y0;
      out_ptr[i1] = y1;
      if (p.sums_stride != 0) {
        const float gs = simd_sum(float(y0) + float(y1));
        if (lane == 0) {
          sums[(size_t)(head * 2 + g) * p.sums_stride + qr] = gs;
        }
      }
    }
  }
}
