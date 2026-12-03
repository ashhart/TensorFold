// Single-stream 0-B TG GQA + R=4 non-causal drafter attention (2x fewer KV reads at long ctx, 0-ULP exact).
[[kernel]] void tf_dory_df_attn_vec_gqa_r4(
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
  const uint G = a.heads / a.groups;
  const uint kv = tg.x;
  const uint head = kv * G + g;
  const uint r0 = tg.y * 4u;
  const uint block = a.first + tg.z;
  if (head >= a.heads || r0 >= a.rows) return;
  const uint from = max(a.floor, block * a.chunk);
  const uint to = min(a.hi, (block + 1u) * a.chunk);
#if DORY_DF_DH == 256
  dory_df_attn_core_r4<false>(Q, K, V, PM, PL, PO, O, head, kv, a.heads, a.groups, a.ring, a.scale,
                              from, to, a.blocks, a.blocks, a.rows, r0,
                              (r0 + 1u) < a.rows, (r0 + 2u) < a.rows, (r0 + 3u) < a.rows, tg.z, lane);
#else
  (void)from; (void)to;
#endif
}

// Batched 0-B TG GQA + R=4 non-causal block attention across B draft blocks (log2 domain matching merge_vec_batch).
[[kernel]] void tf_dory_df_attn_vec_batch_gqa_r4(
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
  const uint b_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - b_idx * a.max_blocks;
  const uint r0 = tg.y * 4u;
  if (b_idx >= a.n_blocks || r0 >= a.rows) return;
  const dory_df_blk_desc desc = descs[b_idx];
  if (blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint kv = tg.x;
  const uint head = kv * G + g;
  if (head >= a.heads) return;
  const uint block = desc.first + blk_z;
  const uint from = max(desc.floor_k, block * a.chunk);
  const uint to = min(desc.hi, (block + 1u) * a.chunk);
  const uint g_r0 = desc.row_base + r0;
#if DORY_DF_DH == 256
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  dory_df_attn_core_r4<true>(Q, K, V, PM, PL, PO, O, head, kv, a.heads, a.groups, a.ring, a.scale,
                             from, to, desc.blocks, a.max_blocks, a.row_stride, g_r0,
                             (r0 + 1u) < a.rows, (r0 + 2u) < a.rows, (r0 + 3u) < a.rows, blk_z, lane);
#else
  (void)from; (void)to; (void)g_r0;
#endif
}

// Batched 0-B TG GQA + R=2 row-paired non-causal block attention across B draft blocks (0-ULP exact).
[[kernel]] void tf_dory_df_attn_vec_batch_gqa_r2(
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
  const uint r0 = tg.y * 2u;
  if (b_idx >= a.n_blocks || r0 >= a.rows) return;
  const dory_df_blk_desc desc = descs[b_idx];
  if (blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint kv = tg.x;
  const uint head = kv * G + g;
  if (head >= a.heads) return;
  const uint block = desc.first + blk_z;
  const uint from = max(desc.floor_k, block * a.chunk);
  const uint to = min(desc.hi, (block + 1u) * a.chunk);
  const size_t ld = (size_t)a.groups * DH;
  const uint g_r0 = desc.row_base + r0;
  const bool has_r1 = (r0 + 1u) < a.rows;
#if DORY_DF_DH == 256
  const device ushort* qu0 = reinterpret_cast<const device ushort*>(Q + ((size_t)g_r0 * a.heads + head) * DH + 8u * lane);
  const device ushort* qu1 = reinterpret_cast<const device ushort*>(Q + ((size_t)(has_r1 ? (g_r0 + 1u) : g_r0) * a.heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>((const device bfloat*)desc.k_ptr);
  const device ushort* v_u = reinterpret_cast<const device ushort*>((const device bfloat*)desc.v_ptr);
  const float scale_log2e = a.scale * 1.44269504089f;
  const float4 q0a = scale_log2e * as_type<float4>(uint4(*(const device ushort4*)qu0) << 16u);
  const float4 q1a = scale_log2e * as_type<float4>(uint4(*(const device ushort4*)(qu0 + 4u)) << 16u);
  const float4 q0b = scale_log2e * as_type<float4>(uint4(*(const device ushort4*)qu1) << 16u);
  const float4 q1b = scale_log2e * as_type<float4>(uint4(*(const device ushort4*)(qu1 + 4u)) << 16u);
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
    const float ev = (lane <= 4u || (lane >= 8u && lane <= 12u)) ? fast::exp2(exp_arg) : 0.0f;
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
      a0 = fma(w00, v0, a0); a1 = fma(w00, v1, a1); b0 = fma(w10, v0, b0); b1 = fma(w10, v1, b1);
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[1] + 4u)) << 16u);
      a0 = fma(w01, v0, a0); a1 = fma(w01, v1, a1); b0 = fma(w11, v0, b0); b1 = fma(w11, v1, b1);
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[2] + 4u)) << 16u);
      a0 = fma(w02, v0, a0); a1 = fma(w02, v1, a1); b0 = fma(w12, v0, b0); b1 = fma(w12, v1, b1);
    }
    {
      const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3])) << 16u);
      const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + ats[3] + 4u)) << 16u);
      a0 = fma(w03, v0, a0); a1 = fma(w03, v1, a1); b0 = fma(w13, v0, b0); b1 = fma(w13, v1, b1);
    }
    top0 = pk0;
    top1 = pk1;
  }
  if (desc.blocks == 1u) {
    const float inv0 = 1.0f / mass0;
    device bfloat* d0 = O + ((size_t)g_r0 * a.heads + head) * DH + 8u * lane;
    *(device bfloat4*)d0 = bfloat4(a0 * inv0);
    *(device bfloat4*)(d0 + 4u) = bfloat4(a1 * inv0);
    if (has_r1) {
      const float inv1 = 1.0f / mass1;
      device bfloat* d1 = O + ((size_t)(g_r0 + 1u) * a.heads + head) * DH + 8u * lane;
      *(device bfloat4*)d1 = bfloat4(b0 * inv1);
      *(device bfloat4*)(d1 + 4u) = bfloat4(b1 * inv1);
    }
    return;
  }
  const size_t slot0 = ((size_t)head * a.row_stride + g_r0) * a.max_blocks + blk_z;
  const size_t slot1 = ((size_t)head * a.row_stride + (g_r0 + 1u)) * a.max_blocks + blk_z;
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
  (void)from; (void)to; (void)ld; (void)g_r0; (void)has_r1;
#endif
}

// Single-stream natural-e merge across key blocks matching tf_dory_df_attn_vec / tf_dory_df_attn_vec_gqa_r2.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_merge_vec(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_df_vec_args& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DH = DORY_DF_DH;
  (void)DH;
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows || a.blocks <= 1u) return;
  const size_t at = (size_t)head * a.rows + row;
  const device float* ms = PM + at * a.blocks;
  const device float* ls = PL + at * a.blocks;
  const uint lane0 = (lane + 32u - a.first % 32u) % 32u;
  float top = -INFINITY;
  for (uint b = lane0; b < a.blocks; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
  for (uint b = lane0; b < a.blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * precise::exp(ms[b] - top) : 0.0f;
  total = simd_sum(total);
#if DORY_DF_DH == 256
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (uint b0 = 0u; b0 < a.blocks; b0 += 32u) {
    const uint idx = b0 + lane;
    const float w_lane = (idx < a.blocks && ls[idx] > 0.0f) ? precise::exp(ms[idx] - top) : 0.0f;
    const uint lim = min(32u, a.blocks - b0);
    for (uint j = 0u; j < lim; ++j) {
      const uint b = b0 + j;
      if (ls[b] <= 0.0f) continue;
      const float f = simd_broadcast(w_lane, ushort(j));
      const device float* po = PO + (at * a.blocks + b) * 256u + 8u * lane;
      acc0 += f * (*(const device float4*)po);
      acc1 += f * (*(const device float4*)(po + 4u));
    }
  }
  const float inv_t = 1.0f / total;
  device bfloat* dst = O + ((size_t)row * a.heads + head) * 256u + 8u * lane;
  *(device bfloat4*)dst = bfloat4(acc0 * inv_t);
  *(device bfloat4*)(dst + 4u) = bfloat4(acc1 * inv_t);
#elif DORY_DF_DH >= 32
  constexpr uint PER = DH / 32u;
  float acc[PER];
  for (uint j = 0u; j < PER; ++j) acc[j] = 0.0f;
  for (uint b = 0u; b < a.blocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = precise::exp(ms[b] - top);
    for (uint j = 0u; j < PER; ++j) acc[j] += f * PO[(at * a.blocks + b) * DH + PER * lane + j];
  }
  for (uint j = 0u; j < PER; ++j) {
    O[((size_t)row * a.heads + head) * DH + PER * lane + j] = bfloat(precise::divide(acc[j], total));
  }
#else
  float acc = 0.0f;
  if (lane < DH) {
    for (uint b = 0u; b < a.blocks; ++b) {
      if (ls[b] <= 0.0f) continue;
      acc += precise::exp(ms[b] - top) * PO[(at * a.blocks + b) * DH + lane];
    }
    O[((size_t)row * a.heads + head) * DH + lane] = bfloat(precise::divide(acc, total));
  }
#endif
}

// Batched merge across key blocks for multi-stream draft blocks.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_df_merge_vec_batch(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_df_vec_batch_args& a [[buffer(3)]],
    constant dory_df_blk_desc* descs [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint DH = DORY_DF_DH;
  (void)DH;
  const uint head = tg.x, row = tg.y, b_idx = tg.z;
  if (head >= a.heads || row >= a.rows || b_idx >= a.n_blocks) return;
  const dory_df_blk_desc desc = descs[b_idx];
  if (desc.blocks <= 1u) return;
  const uint g_row = desc.row_base + row;
  const size_t at = (size_t)head * a.row_stride + g_row;
  const device float* ms = PM + at * a.max_blocks;
  const device float* ls = PL + at * a.max_blocks;
  const uint lane0 = (lane + 32u - desc.first % 32u) % 32u;
  float top = -INFINITY;
  for (uint b = lane0; b < desc.blocks; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
#if DORY_DF_DH == 256
  for (uint b = lane0; b < desc.blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * fast::exp2(ms[b] - top) : 0.0f;
  total = simd_sum(total);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (uint b0 = 0u; b0 < desc.blocks; b0 += 32u) {
    const uint idx = b0 + lane;
    const float w_lane = (idx < desc.blocks && ls[idx] > 0.0f) ? fast::exp2(ms[idx] - top) : 0.0f;
    const uint lim = min(32u, desc.blocks - b0);
    for (uint j = 0u; j < lim; ++j) {
      const uint b = b0 + j;
      if (ls[b] <= 0.0f) continue;
      const float f = simd_broadcast(w_lane, ushort(j));
      const device float* po = PO + (at * a.max_blocks + b) * 256u + 8u * lane;
      acc0 = fma(f, *(const device float4*)po, acc0);
      acc1 = fma(f, *(const device float4*)(po + 4u), acc1);
    }
  }
  const float inv_t = 1.0f / total;
  device bfloat* dst = O + ((size_t)g_row * a.heads + head) * 256u + 8u * lane;
  *(device bfloat4*)dst = bfloat4(acc0 * inv_t);
  *(device bfloat4*)(dst + 4u) = bfloat4(acc1 * inv_t);
#elif DORY_DF_DH >= 32
  for (uint b = lane0; b < desc.blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * precise::exp(ms[b] - top) : 0.0f;
  total = simd_sum(total);
  constexpr uint PER = DH / 32u;
  float acc[PER];
  for (uint j = 0u; j < PER; ++j) acc[j] = 0.0f;
  for (uint b = 0u; b < desc.blocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = precise::exp(ms[b] - top);
    for (uint j = 0u; j < PER; ++j) acc[j] += f * PO[(at * a.max_blocks + b) * DH + PER * lane + j];
  }
  for (uint j = 0u; j < PER; ++j) {
    O[((size_t)g_row * a.heads + head) * DH + PER * lane + j] = bfloat(precise::divide(acc[j], total));
  }
#else
  for (uint b = lane0; b < desc.blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * precise::exp(ms[b] - top) : 0.0f;
  total = simd_sum(total);
  float acc = 0.0f;
  if (lane < DH) {
    for (uint b = 0u; b < desc.blocks; ++b) {
      if (ls[b] <= 0.0f) continue;
      acc += precise::exp(ms[b] - top) * PO[(at * a.max_blocks + b) * DH + lane];
    }
    O[((size_t)g_row * a.heads + head) * DH + lane] = bfloat(precise::divide(acc, total));
  }
#endif
}

// Qwen3 SwiGLU: out[r, c] = bf16(silu(gate[r, c]) * up[r, c]) (bfloat4 vectorized fast path, 0-ULP exact).
[[kernel]] void tf_dory_df_swiglu(const device bfloat* gate [[buffer(0)]],
                                  const device bfloat* up [[buffer(1)]],
                                  constant dory_df_norm_args& a [[buffer(2)]],
                                  device bfloat* out [[buffer(3)]],
                                  uint2 p [[thread_position_in_grid]]) {
  if ((a.width & 3u) == 0u) {
    const uint w4 = a.width >> 2u;
    if (p.x >= w4 || p.y >= a.rows) return;
    const size_t at = (size_t)p.y * a.width + (p.x << 2u);
    const float4 g = float4(*(const device bfloat4*)(gate + at));
    const float4 u = float4(*(const device bfloat4*)(up + at));
    const float4 sg = float4(
        precise::divide(g.x, 1.0f + precise::exp(-g.x)),
        precise::divide(g.y, 1.0f + precise::exp(-g.y)),
        precise::divide(g.z, 1.0f + precise::exp(-g.z)),
        precise::divide(g.w, 1.0f + precise::exp(-g.w)));
    *(device bfloat4*)(out + at) = bfloat4(sg * u);
    return;
  }
  if (p.x >= a.width || p.y >= a.rows) return;
  const size_t at = (size_t)p.y * a.width + p.x;
  const float g = float(gate[at]);
  const float silu_g = precise::divide(g, 1.0f + precise::exp(-g));
  out[at] = bfloat(silu_g * float(up[at]));
}
