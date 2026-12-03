// Batched multi-block Q/K RMSNorm + RoPE + KV ring scatter for draft blocks.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_qk_norm_rope_batch(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    const device bfloat* q_norm [[buffer(3)]],
    const device bfloat* k_norm [[buffer(4)]],
    const device float* inv [[buffer(5)]],
    constant dory_df_qk_batch_args& a [[buffer(6)]],
    constant dory_df_blk_desc* descs [[buffer(7)]],
    device bfloat* QN [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, b_idx = tg.z;
  if (unit >= a.heads + 2u * a.kv_heads || row >= a.rows || b_idx >= a.n_blocks) return;
  const dory_df_blk_desc desc = descs[b_idx];
  const uint dh = a.head_dim;
  const uint half_dh = dh >> 1u;
  const uint g_row = desc.row_base + row;
  if (unit >= a.heads + a.kv_heads) {
    const uint head = unit - (a.heads + a.kv_heads);
    const size_t slot = a.ring ? ((size_t)(desc.anchor + row) % a.ring) : (size_t)(desc.anchor + row);
    const size_t kvw = (size_t)a.kv_heads * dh;
    device bfloat* vc = (device bfloat*)desc.v_ptr + slot * kvw + (size_t)head * dh;
    const device bfloat* vsrc = V + (size_t)g_row * a.kv_stride + (size_t)head * dh;
    if (dh == 256u) {
      *(device bfloat4*)(vc + 8u * lane) = *(const device bfloat4*)(vsrc + 8u * lane);
      *(device bfloat4*)(vc + 8u * lane + 4u) = *(const device bfloat4*)(vsrc + 8u * lane + 4u);
    } else {
      for (uint d = lane; d < dh; d += 32u) vc[d] = vsrc[d];
    }
    return;
  }
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device bfloat* src = is_q ? (Q + (size_t)g_row * a.q_stride + (size_t)head * dh)
                                  : (K + (size_t)g_row * a.kv_stride + (size_t)head * dh);
  const device bfloat* nw = is_q ? q_norm : k_norm;
  float x0[4], x1[4];
  float ss = 0.0f;
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      x0[j] = float(src[d]);
      x1[j] = float(src[d + half_dh]);
      ss = fma(x0[j], x0[j], ss);
      ss = fma(x1[j], x1[j], ss);
    } else {
      x0[j] = 0.0f;
      x1[j] = 0.0f;
    }
  }
  const float inv_rms = precise::divide(1.0f, precise::sqrt(simd_sum(ss) / float(dh) + a.eps));
  const float position = float(desc.anchor + row);
  device bfloat* dst = is_q
      ? (QN + ((size_t)g_row * a.heads + head) * dh)
      : ((device bfloat*)desc.k_ptr + (a.ring ? ((size_t)(desc.anchor + row) % a.ring) : (size_t)(desc.anchor + row)) * ((size_t)a.kv_heads * dh) + (size_t)head * dh);
  DORY_DF_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    if (d < half_dh) {
      const float n0 = float(bfloat(x0[j] * inv_rms * float(nw[d])));
      const float n1 = float(bfloat(x1[j] * inv_rms * float(nw[d + half_dh])));
      const float ang = position * inv[d];
      const float c = precise::cos(ang);
      const float sn = precise::sin(ang);
      dst[d] = bfloat(n0 * c - n1 * sn);
      dst[d + half_dh] = bfloat(n1 * c + n0 * sn);
    }
  }
}

// Batched GQA non-causal block attention partials across B draft blocks.
[[kernel]] void tf_dory_df_attn_vec_batch(
    const device bfloat* Q [[buffer(0)]],
    constant dory_df_vec_batch_args& a [[buffer(1)]],
    constant dory_df_blk_desc* descs [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device bfloat* O [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DH = DORY_DF_DH;
  const uint b_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - b_idx * a.max_blocks;
  const uint row = tg.y;
  if (b_idx >= a.n_blocks || row >= a.rows) return;
  const dory_df_blk_desc desc = descs[b_idx];
  if (blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint kv = tg.x;
  const uint head = kv * G + g;
  if (head >= a.heads) return;
  const uint block = desc.first + blk_z;
  const uint from = max(desc.floor_k, block * a.chunk);
  const uint to = min(desc.hi, (block + 1u) * a.chunk);
  const uint g_row = desc.row_base + row;
  const size_t ld = (size_t)a.groups * DH;
  const size_t slot = ((size_t)head * a.row_stride + g_row) * a.max_blocks + blk_z;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
#if DORY_DF_DH == 256
  const float scale_log2e = a.scale * 1.44269504089f;
  const device bfloat* qp = Q + ((size_t)g_row * a.heads + head) * DH + 8u * lane;
  const float4 q0 = scale_log2e * float4(*(const device bfloat4*)qp);
  const float4 q1 = scale_log2e * float4(*(const device bfloat4*)(qp + 4u));
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = a.ring ? (from % a.ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float score[4];
    size_t ats[4];
    DORY_DF_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (a.ring != 0u && cur == a.ring) cur = 0u;
      }
      const float sc = simd_sum(dot(q0, float4(*(const device bfloat4*)(K + at))) +
                                dot(q1, float4(*(const device bfloat4*)(K + at + 4u))));
      score[u] = live ? sc : -INFINITY;
    }
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = (top == -INFINITY) ? 0.0f : fast::exp2(top - peak);
    mass *= rescale;
    acc0 *= rescale;
    acc1 *= rescale;
    DORY_DF_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float w = (i0 + u < to) ? fast::exp2(score[u] - peak) : 0.0f;
      mass += w;
      acc0 = fma(w, float4(*(const device bfloat4*)(V + ats[u])), acc0);
      acc1 = fma(w, float4(*(const device bfloat4*)(V + ats[u] + 4u)), acc1);
    }
    top = peak;
  }
  if (desc.blocks == 1u) {
    const float inv_m = 1.0f / mass;
    device bfloat* dst = O + ((size_t)g_row * a.heads + head) * DH + 8u * lane;
    *(device bfloat4*)dst = bfloat4(acc0 * inv_m);
    *(device bfloat4*)(dst + 4u) = bfloat4(acc1 * inv_m);
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  *(device float4*)(PO + slot * DH + 8u * lane) = acc0;
  *(device float4*)(PO + slot * DH + 8u * lane + 4u) = acc1;
#else
  constexpr uint PER = (DH + 31u) / 32u;
  float qv[PER], acc[PER];
  for (uint j = 0u; j < PER; ++j) {
    const uint d = lane + 32u * j;
    qv[j] = (d < DH) ? (a.scale * float(Q[((size_t)g_row * a.heads + head) * DH + d])) : 0.0f;
    acc[j] = 0.0f;
  }
  float top = -INFINITY, mass = 0.0f;
  for (uint i = from; i < to; ++i) {
    const size_t at = (size_t)(a.ring ? i % a.ring : i) * ld + (size_t)kv * DH;
    float sc_part = 0.0f;
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) sc_part = fma(qv[j], float(K[at + d]), sc_part);
    }
    const float sc = simd_sum(sc_part);
    const float peak = max(top, sc);
    const float rescale = (top == -INFINITY) ? 0.0f : precise::exp(top - peak);
    const float w = precise::exp(sc - peak);
    mass = mass * rescale + w;
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) acc[j] = acc[j] * rescale + w * float(V[at + d]);
    }
    top = peak;
  }
  if (desc.blocks == 1u) {
    for (uint j = 0u; j < PER; ++j) {
      const uint d = lane + 32u * j;
      if (d < DH) O[((size_t)g_row * a.heads + head) * DH + d] = bfloat(precise::divide(acc[j], mass));
    }
    return;
  }
  if (lane == 0u) {
    PM[slot] = top;
    PL[slot] = mass;
  }
  for (uint j = 0u; j < PER; ++j) {
    const uint d = lane + 32u * j;
    if (d < DH) PO[slot * DH + d] = acc[j];
  }
#endif
}

// 0-B TG GQA + R=2 row-paired non-causal block attention (8x fewer KV DRAM reads & 2x fewer exp, 0-ULP exact).
[[kernel]] void tf_dory_df_attn_vec_gqa_r2(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_df_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DH = DORY_DF_DH;
  const uint G = a.heads / a.groups;
  const uint kv = tg.x;
  const uint head = kv * G + g;
  const uint r0 = tg.y * 2u;
  const uint block = a.first + tg.z;
  if (head >= a.heads || r0 >= a.rows) return;
  const uint from = max(a.floor, block * a.chunk);
  const uint to = min(a.hi, (block + 1u) * a.chunk);
  const size_t ld = (size_t)a.groups * DH;
  const bool has_r1 = (r0 + 1u) < a.rows;
#if DORY_DF_DH == 256
  const size_t slot0 = ((size_t)head * a.rows + r0) * a.blocks + tg.z;
  const size_t slot1 = ((size_t)head * a.rows + (r0 + 1u)) * a.blocks + tg.z;
  const device ushort* qu0 = reinterpret_cast<const device ushort*>(Q + ((size_t)r0 * a.heads + head) * DH + 8u * lane);
  const device ushort* qu1 = reinterpret_cast<const device ushort*>(Q + ((size_t)(has_r1 ? (r0 + 1u) : r0) * a.heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float4 q0a = a.scale * as_type<float4>(uint4(*(const device ushort4*)qu0) << 16u);
  const float4 q1a = a.scale * as_type<float4>(uint4(*(const device ushort4*)(qu0 + 4u)) << 16u);
  const float4 q0b = a.scale * as_type<float4>(uint4(*(const device ushort4*)qu1) << 16u);
  const float4 q1b = a.scale * as_type<float4>(uint4(*(const device ushort4*)(qu1 + 4u)) << 16u);
  float4 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  float top0 = -INFINITY, mass0 = 0.0f;
  float top1 = -INFINITY, mass1 = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = a.ring ? (from % a.ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float sc0[4], sc1[4];
    size_t ats[4];
    DORY_DF_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (a.ring != 0u && cur == a.ring) cur = 0u;
      }
      const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u);
      const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u);
      const float d0 = simd_sum(dot(q0a, k0) + dot(q1a, k1));
      const float d1 = simd_sum(dot(q0b, k0) + dot(q1b, k1));
      sc0[u] = live ? d0 : -INFINITY;
      sc1[u] = live ? d1 : -INFINITY;
    }
    const float pk0 = max(max(top0, max(sc0[0], sc0[1])), max(sc0[2], sc0[3]));
    const float pk1 = max(max(top1, max(sc1[0], sc1[1])), max(sc1[2], sc1[3]));
    float exp_arg = 0.0f;
    if (lane == 0u) exp_arg = top0 - pk0;
    else if (lane == 1u) exp_arg = sc0[0] - pk0;
    else if (lane == 2u) exp_arg = sc0[1] - pk0;
    else if (lane == 3u) exp_arg = sc0[2] - pk0;
    else if (lane == 4u) exp_arg = sc0[3] - pk0;
    else if (lane == 8u) exp_arg = top1 - pk1;
    else if (lane == 9u) exp_arg = sc1[0] - pk1;
    else if (lane == 10u) exp_arg = sc1[1] - pk1;
    else if (lane == 11u) exp_arg = sc1[2] - pk1;
    else if (lane == 12u) exp_arg = sc1[3] - pk1;
    const float ev = (lane <= 4u || (lane >= 8u && lane <= 12u)) ? precise::exp(exp_arg) : 0.0f;
    const float rs0 = (top0 == -INFINITY) ? 0.0f : simd_broadcast(ev, 0u);
    const float rs1 = (top1 == -INFINITY) ? 0.0f : simd_broadcast(ev, 8u);
    mass0 *= rs0; a0 *= rs0; a1 *= rs0;
    mass1 *= rs1; b0 *= rs1; b1 *= rs1;
    const float w00 = (i0 + 0u < to) ? simd_broadcast(ev, 1u) : 0.0f;
    const float w01 = (i0 + 1u < to) ? simd_broadcast(ev, 2u) : 0.0f;
    const float w02 = (i0 + 2u < to) ? simd_broadcast(ev, 3u) : 0.0f;
    const float w03 = (i0 + 3u < to) ? simd_broadcast(ev, 4u) : 0.0f;
    const float w10 = (i0 + 0u < to) ? simd_broadcast(ev, 9u) : 0.0f;
    const float w11 = (i0 + 1u < to) ? simd_broadcast(ev, 10u) : 0.0f;
    const float w12 = (i0 + 2u < to) ? simd_broadcast(ev, 11u) : 0.0f;
    const float w13 = (i0 + 3u < to) ? simd_broadcast(ev, 12u) : 0.0f;
    mass0 = (((mass0 + w00) + w01) + w02) + w03;
    mass1 = (((mass1 + w10) + w11) + w12) + w13;
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[0])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[0] + 4u)) << 16u);
      a0 += w00 * v0; a1 += w00 * v1; b0 += w10 * v0; b1 += w10 * v1;
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1] + 4u)) << 16u);
      a0 += w01 * v0; a1 += w01 * v1; b0 += w11 * v0; b1 += w11 * v1;
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2] + 4u)) << 16u);
      a0 += w02 * v0; a1 += w02 * v1; b0 += w12 * v0; b1 += w12 * v1;
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3] + 4u)) << 16u);
      a0 += w03 * v0; a1 += w03 * v1; b0 += w13 * v0; b1 += w13 * v1;
    }
    top0 = pk0;
    top1 = pk1;
  }
  if (a.blocks == 1u) {
    const float inv0 = 1.0f / mass0;
    device bfloat* d0 = O + ((size_t)r0 * a.heads + head) * DH + 8u * lane;
    *(device bfloat4*)d0 = bfloat4(a0 * inv0);
    *(device bfloat4*)(d0 + 4u) = bfloat4(a1 * inv0);
    if (has_r1) {
      const float inv1 = 1.0f / mass1;
      device bfloat* d1 = O + ((size_t)(r0 + 1u) * a.heads + head) * DH + 8u * lane;
      *(device bfloat4*)d1 = bfloat4(b0 * inv1);
      *(device bfloat4*)(d1 + 4u) = bfloat4(b1 * inv1);
    }
    return;
  }
  if (lane == 0u) {
    PM[slot0] = top0; PL[slot0] = mass0;
    if (has_r1) { PM[slot1] = top1; PL[slot1] = mass1; }
  }
  *(device float4*)(PO + slot0 * DH + 8u * lane) = a0;
  *(device float4*)(PO + slot0 * DH + 8u * lane + 4u) = a1;
  if (has_r1) {
    *(device float4*)(PO + slot1 * DH + 8u * lane) = b0;
    *(device float4*)(PO + slot1 * DH + 8u * lane + 4u) = b1;
  }
#else
  (void)has_r1;
  (void)from; (void)to; (void)ld;
#endif
}

#if DORY_DF_DH == 256
// Zero-array named-register 0-ULP R=4 non-causal drafter attention core (4 rows share K/V loads + 1 parallel exp).
template <bool USE_EXP2>
inline void dory_df_attn_core_r4(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device float* PM,
    device float* PL,
    device float* PO,
    device bfloat* O,
    uint head,
    uint kv,
    uint heads,
    uint groups,
    uint ring,
    float scale,
    uint from,
    uint to,
    uint blks,
    uint blk_stride,
    uint row_stride,
    uint g_r0,
    bool has1,
    bool has2,
    bool has3,
    uint blk_z,
    uint lane) {
  constexpr uint DH = 256u;
  const size_t ld = (size_t)groups * DH;
  const device ushort* qu0 = reinterpret_cast<const device ushort*>(Q + ((size_t)g_r0 * heads + head) * DH + 8u * lane);
  const device ushort* qu1 = reinterpret_cast<const device ushort*>(Q + ((size_t)(has1 ? (g_r0 + 1u) : g_r0) * heads + head) * DH + 8u * lane);
  const device ushort* qu2 = reinterpret_cast<const device ushort*>(Q + ((size_t)(has2 ? (g_r0 + 2u) : g_r0) * heads + head) * DH + 8u * lane);
  const device ushort* qu3 = reinterpret_cast<const device ushort*>(Q + ((size_t)(has3 ? (g_r0 + 3u) : g_r0) * heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float eff_scale = USE_EXP2 ? (scale * 1.44269504089f) : scale;
  const float4 q0a = eff_scale * as_type<float4>(uint4(*(const device ushort4*)qu0) << 16u);
  const float4 q1a = eff_scale * as_type<float4>(uint4(*(const device ushort4*)(qu0 + 4u)) << 16u);
  const float4 q0b = eff_scale * as_type<float4>(uint4(*(const device ushort4*)qu1) << 16u);
  const float4 q1b = eff_scale * as_type<float4>(uint4(*(const device ushort4*)(qu1 + 4u)) << 16u);
  const float4 q0c = eff_scale * as_type<float4>(uint4(*(const device ushort4*)qu2) << 16u);
  const float4 q1c = eff_scale * as_type<float4>(uint4(*(const device ushort4*)(qu2 + 4u)) << 16u);
  const float4 q0d = eff_scale * as_type<float4>(uint4(*(const device ushort4*)qu3) << 16u);
  const float4 q1d = eff_scale * as_type<float4>(uint4(*(const device ushort4*)(qu3 + 4u)) << 16u);
  float4 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  float4 c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
  float top0 = -INFINITY, mass0 = 0.0f;
  float top1 = -INFINITY, mass1 = 0.0f;
  float top2 = -INFINITY, mass2 = 0.0f;
  float top3 = -INFINITY, mass3 = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = ring ? (from % ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    const bool lv0 = i0 < to;
    const size_t at0 = (size_t)(lv0 ? cur : safe_from) * ld + kv_off;
    if (lv0) { cur += 1u; if (ring != 0u && cur == ring) cur = 0u; }
    const float4 k00 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at0)) << 16u);
    const float4 k01 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at0 + 4u)) << 16u);
    const float s00 = lv0 ? simd_sum(dot(q0a, k00) + dot(q1a, k01)) : -INFINITY;
    const float s10 = lv0 ? simd_sum(dot(q0b, k00) + dot(q1b, k01)) : -INFINITY;
    const float s20 = lv0 ? simd_sum(dot(q0c, k00) + dot(q1c, k01)) : -INFINITY;
    const float s30 = lv0 ? simd_sum(dot(q0d, k00) + dot(q1d, k01)) : -INFINITY;

    const bool lv1 = (i0 + 1u) < to;
    const size_t at1 = (size_t)(lv1 ? cur : safe_from) * ld + kv_off;
    if (lv1) { cur += 1u; if (ring != 0u && cur == ring) cur = 0u; }
    const float4 k10 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at1)) << 16u);
    const float4 k11 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at1 + 4u)) << 16u);
    const float s01 = lv1 ? simd_sum(dot(q0a, k10) + dot(q1a, k11)) : -INFINITY;
    const float s11 = lv1 ? simd_sum(dot(q0b, k10) + dot(q1b, k11)) : -INFINITY;
    const float s21 = lv1 ? simd_sum(dot(q0c, k10) + dot(q1c, k11)) : -INFINITY;
    const float s31 = lv1 ? simd_sum(dot(q0d, k10) + dot(q1d, k11)) : -INFINITY;

    const bool lv2 = (i0 + 2u) < to;
    const size_t at2 = (size_t)(lv2 ? cur : safe_from) * ld + kv_off;
    if (lv2) { cur += 1u; if (ring != 0u && cur == ring) cur = 0u; }
    const float4 k20 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at2)) << 16u);
    const float4 k21 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at2 + 4u)) << 16u);
    const float s02 = lv2 ? simd_sum(dot(q0a, k20) + dot(q1a, k21)) : -INFINITY;
    const float s12 = lv2 ? simd_sum(dot(q0b, k20) + dot(q1b, k21)) : -INFINITY;
    const float s22 = lv2 ? simd_sum(dot(q0c, k20) + dot(q1c, k21)) : -INFINITY;
    const float s32 = lv2 ? simd_sum(dot(q0d, k20) + dot(q1d, k21)) : -INFINITY;

    const bool lv3 = (i0 + 3u) < to;
    const size_t at3 = (size_t)(lv3 ? cur : safe_from) * ld + kv_off;
    if (lv3) { cur += 1u; if (ring != 0u && cur == ring) cur = 0u; }
    const float4 k30 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at3)) << 16u);
    const float4 k31 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at3 + 4u)) << 16u);
    const float s03 = lv3 ? simd_sum(dot(q0a, k30) + dot(q1a, k31)) : -INFINITY;
    const float s13 = lv3 ? simd_sum(dot(q0b, k30) + dot(q1b, k31)) : -INFINITY;
    const float s23 = lv3 ? simd_sum(dot(q0c, k30) + dot(q1c, k31)) : -INFINITY;
    const float s33 = lv3 ? simd_sum(dot(q0d, k30) + dot(q1d, k31)) : -INFINITY;

    const float pk0 = max(max(top0, max(s00, s01)), max(s02, s03));
    const float pk1 = max(max(top1, max(s10, s11)), max(s12, s13));
    const float pk2 = max(max(top2, max(s20, s21)), max(s22, s23));
    const float pk3 = max(max(top3, max(s30, s31)), max(s32, s33));

    float exp_arg = 0.0f;
    const uint grp = lane >> 3u;
    const uint sub = lane & 7u;
    if (sub <= 4u) {
      if (grp == 0u) exp_arg = (sub == 0u) ? (top0 - pk0) : (sub == 1u) ? (s00 - pk0) : (sub == 2u) ? (s01 - pk0) : (sub == 3u) ? (s02 - pk0) : (s03 - pk0);
      else if (grp == 1u) exp_arg = (sub == 0u) ? (top1 - pk1) : (sub == 1u) ? (s10 - pk1) : (sub == 2u) ? (s11 - pk1) : (sub == 3u) ? (s12 - pk1) : (s13 - pk1);
      else if (grp == 2u) exp_arg = (sub == 0u) ? (top2 - pk2) : (sub == 1u) ? (s20 - pk2) : (sub == 2u) ? (s21 - pk2) : (sub == 3u) ? (s22 - pk2) : (s23 - pk2);
      else exp_arg = (sub == 0u) ? (top3 - pk3) : (sub == 1u) ? (s30 - pk3) : (sub == 2u) ? (s31 - pk3) : (sub == 3u) ? (s32 - pk3) : (s33 - pk3);
    }
    const float ev = (sub <= 4u) ? (USE_EXP2 ? fast::exp2(exp_arg) : precise::exp(exp_arg)) : 0.0f;

    const float rs0 = (top0 == -INFINITY) ? 0.0f : simd_broadcast(ev, 0u);
    const float rs1 = (top1 == -INFINITY) ? 0.0f : simd_broadcast(ev, 8u);
    const float rs2 = (top2 == -INFINITY) ? 0.0f : simd_broadcast(ev, 16u);
    const float rs3 = (top3 == -INFINITY) ? 0.0f : simd_broadcast(ev, 24u);
    mass0 *= rs0; a0 *= rs0; a1 *= rs0;
    mass1 *= rs1; b0 *= rs1; b1 *= rs1;
    mass2 *= rs2; c0 *= rs2; c1 *= rs2;
    mass3 *= rs3; d0 *= rs3; d1 *= rs3;

    const float w00 = lv0 ? simd_broadcast(ev, 1u) : 0.0f;
    const float w01 = lv1 ? simd_broadcast(ev, 2u) : 0.0f;
    const float w02 = lv2 ? simd_broadcast(ev, 3u) : 0.0f;
    const float w03 = lv3 ? simd_broadcast(ev, 4u) : 0.0f;
    const float w10 = lv0 ? simd_broadcast(ev, 9u) : 0.0f;
    const float w11 = lv1 ? simd_broadcast(ev, 10u) : 0.0f;
    const float w12 = lv2 ? simd_broadcast(ev, 11u) : 0.0f;
    const float w13 = lv3 ? simd_broadcast(ev, 12u) : 0.0f;
    const float w20 = lv0 ? simd_broadcast(ev, 17u) : 0.0f;
    const float w21 = lv1 ? simd_broadcast(ev, 18u) : 0.0f;
    const float w22 = lv2 ? simd_broadcast(ev, 19u) : 0.0f;
    const float w23 = lv3 ? simd_broadcast(ev, 20u) : 0.0f;
    const float w30 = lv0 ? simd_broadcast(ev, 25u) : 0.0f;
    const float w31 = lv1 ? simd_broadcast(ev, 26u) : 0.0f;
    const float w32 = lv2 ? simd_broadcast(ev, 27u) : 0.0f;
    const float w33 = lv3 ? simd_broadcast(ev, 28u) : 0.0f;

    mass0 = (((mass0 + w00) + w01) + w02) + w03;
    mass1 = (((mass1 + w10) + w11) + w12) + w13;
    mass2 = (((mass2 + w20) + w21) + w22) + w23;
    mass3 = (((mass3 + w30) + w31) + w32) + w33;

    #define DORY_DF_R4_VACC(AT, W0, W1, W2, W3) \
      { \
        const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + (AT))) << 16u); \
        const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + (AT) + 4u)) << 16u); \
        if (USE_EXP2) { \
          a0 = fma(W0, v0, a0); a1 = fma(W0, v1, a1); b0 = fma(W1, v0, b0); b1 = fma(W1, v1, b1); \
          c0 = fma(W2, v0, c0); c1 = fma(W2, v1, c1); d0 = fma(W3, v0, d0); d1 = fma(W3, v1, d1); \
        } else { \
          a0 += (W0) * v0; a1 += (W0) * v1; b0 += (W1) * v0; b1 += (W1) * v1; \
          c0 += (W2) * v0; c1 += (W2) * v1; d0 += (W3) * v0; d1 += (W3) * v1; \
        } \
      }
    DORY_DF_R4_VACC(at0, w00, w10, w20, w30)
    DORY_DF_R4_VACC(at1, w01, w11, w21, w31)
    DORY_DF_R4_VACC(at2, w02, w12, w22, w32)
    DORY_DF_R4_VACC(at3, w03, w13, w23, w33)
    #undef DORY_DF_R4_VACC
    top0 = pk0; top1 = pk1; top2 = pk2; top3 = pk3;
  }
  if (blks == 1u) {
    const float inv0 = 1.0f / mass0;
    device bfloat* o0 = O + ((size_t)g_r0 * heads + head) * DH + 8u * lane;
    *(device bfloat4*)o0 = bfloat4(a0 * inv0);
    *(device bfloat4*)(o0 + 4u) = bfloat4(a1 * inv0);
    if (has1) {
      const float inv1 = 1.0f / mass1;
      device bfloat* o1 = O + ((size_t)(g_r0 + 1u) * heads + head) * DH + 8u * lane;
      *(device bfloat4*)o1 = bfloat4(b0 * inv1);
      *(device bfloat4*)(o1 + 4u) = bfloat4(b1 * inv1);
    }
    if (has2) {
      const float inv2 = 1.0f / mass2;
      device bfloat* o2 = O + ((size_t)(g_r0 + 2u) * heads + head) * DH + 8u * lane;
      *(device bfloat4*)o2 = bfloat4(c0 * inv2);
      *(device bfloat4*)(o2 + 4u) = bfloat4(c1 * inv2);
    }
    if (has3) {
      const float inv3 = 1.0f / mass3;
      device bfloat* o3 = O + ((size_t)(g_r0 + 3u) * heads + head) * DH + 8u * lane;
      *(device bfloat4*)o3 = bfloat4(d0 * inv3);
      *(device bfloat4*)(o3 + 4u) = bfloat4(d1 * inv3);
    }
    return;
  }
  const size_t slot0 = ((size_t)head * row_stride + g_r0) * blk_stride + blk_z;
  const size_t slot1 = ((size_t)head * row_stride + (g_r0 + 1u)) * blk_stride + blk_z;
  const size_t slot2 = ((size_t)head * row_stride + (g_r0 + 2u)) * blk_stride + blk_z;
  const size_t slot3 = ((size_t)head * row_stride + (g_r0 + 3u)) * blk_stride + blk_z;
  if (lane == 0u) {
    PM[slot0] = top0; PL[slot0] = mass0;
    if (has1) { PM[slot1] = top1; PL[slot1] = mass1; }
    if (has2) { PM[slot2] = top2; PL[slot2] = mass2; }
    if (has3) { PM[slot3] = top3; PL[slot3] = mass3; }
  }
  *(device float4*)(PO + slot0 * DH + 8u * lane) = a0;
  *(device float4*)(PO + slot0 * DH + 8u * lane + 4u) = a1;
  if (has1) {
    *(device float4*)(PO + slot1 * DH + 8u * lane) = b0;
    *(device float4*)(PO + slot1 * DH + 8u * lane + 4u) = b1;
  }
  if (has2) {
    *(device float4*)(PO + slot2 * DH + 8u * lane) = c0;
    *(device float4*)(PO + slot2 * DH + 8u * lane + 4u) = c1;
  }
  if (has3) {
    *(device float4*)(PO + slot3 * DH + 8u * lane) = d0;
    *(device float4*)(PO + slot3 * DH + 8u * lane + 4u) = d1;
  }
}
#endif
