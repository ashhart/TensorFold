[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_decode_vec(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint G = a.heads / a.groups;
  dory_decode_vec_body(Q, K, V, a, PM, PL, PO, O, tg.x, tg.x / G, tg.y, tg.z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint G = a.heads / a.groups;
  dory_decode_vec_body(Q, K, V, a, PM, PL, PO, O, tg.x * G + g, tg.x, tg.y, tg.z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_batch(
    const device bfloat* Q [[buffer(0)]],
    constant dory_vec_batch_args& a [[buffer(1)]],
    constant dory_seg_desc* segs [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device bfloat* O [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint seg_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - seg_idx * a.max_blocks;
  if (seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  const uint row = tg.y;
  if (row >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const uint q_row = desc.row_off + row;
  dory_decode_vec_core<false>(Q, (const device bfloat*)desc.k_ptr, (const device bfloat*)desc.v_ptr,
                              PM, PL, PO, O, nullptr, nullptr, head, tg.x, q_row, desc.p0 + row, a.heads, a.groups, desc.ring, a.window,
                              desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, q_row, a.max_blocks, blk_z, lane);
}

// 0-B TG R=2 row-paired vectorized attention partials halving KV DRAM reads & exp ALU (0-ULP to dory_decode_vec_...
template <bool GATE = false>
inline void dory_decode_vec_core_r2(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    device float* PM,
    device float* PL,
    device float* PO,
    device bfloat* O,
    const device float* SIG,
    device float* SS,
    uint head,
    uint kv,
    uint q_row0,
    uint pos0,
    uint part_row0,
    uint q_row1,
    uint pos1,
    uint part_row1,
    uint heads,
    uint groups,
    uint ring,
    uint window,
    uint blocks,
    uint chunk,
    uint first,
    float scale,
    uint part_rows,
    uint slot_blocks,
    uint blk_z,
    uint lane) {
  constexpr uint DH = DORY_DH;
  if (head >= heads || blk_z >= blocks) return;
#if DORY_DH == 256
  const uint block = first + blk_z;
  const uint floor0 = (window != 0u && pos0 + 1u > window) ? (pos0 + 1u - window) : 0u;
  const uint from0 = max(floor0, block * chunk);
  const uint to0 = min(pos0 + 1u, (block + 1u) * chunk);
  const uint floor1 = (window != 0u && pos1 + 1u > window) ? (pos1 + 1u - window) : 0u;
  const uint from1 = max(floor1, block * chunk);
  const uint to1 = min(pos1 + 1u, (block + 1u) * chunk);
  if (from0 != from1 || from0 >= to0 || from1 >= to1) {
    dory_decode_vec_core<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0, pos0, heads, groups, ring,
                               window, blocks, chunk, first, scale, part_rows, part_row0, slot_blocks, blk_z, lane);
    dory_decode_vec_core<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row1, pos1, heads, groups, ring,
                               window, blocks, chunk, first, scale, part_rows, part_row1, slot_blocks, blk_z, lane);
    return;
  }
  const uint to_max = max(to0, to1);
  constexpr float kLog2e = 1.44269504089f;
  const float s_log2 = scale * kLog2e;
  const size_t ld = (size_t)groups * DH;
  const size_t slot0 = ((size_t)head * part_rows + part_row0) * slot_blocks + blk_z;
  const size_t slot1 = ((size_t)head * part_rows + part_row1) * slot_blocks + blk_z;
  const device ushort* qu0 = reinterpret_cast<const device ushort*>(Q + ((size_t)q_row0 * heads + head) * DH + 8u * lane);
  const device ushort* qu1 = reinterpret_cast<const device ushort*>(Q + ((size_t)q_row1 * heads + head) * DH + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float4 q0a = s_log2 * as_type<float4>(uint4(*(const device ushort4*)qu0) << 16u);
  const float4 q1a = s_log2 * as_type<float4>(uint4(*(const device ushort4*)(qu0 + 4u)) << 16u);
  const float4 q0b = s_log2 * as_type<float4>(uint4(*(const device ushort4*)qu1) << 16u);
  const float4 q1b = s_log2 * as_type<float4>(uint4(*(const device ushort4*)(qu1 + 4u)) << 16u);
  float4 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  float top0 = -INFINITY, mass0 = 0.0f;
  float top1 = -INFINITY, mass1 = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = ring ? (from0 % ring) : from0;
  uint cur = safe_from;
  for (uint i0 = from0; i0 < to_max; i0 += 4u) {
    float dp0[4], dp1[4];
    size_t ats[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live_any = i0 + u < to_max;
      const size_t at = (size_t)(live_any ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live_any) {
        cur += 1u;
        if (ring != 0u && cur == ring) cur = 0u;
      }
      const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u);
      const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u);
      dp0[u] = dot(q0a, k0) + dot(q1a, k1);
      dp1[u] = dot(q0b, k0) + dot(q1b, k1);
    }
    float sc0[4], sc1[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float d0 = simd_sum(dp0[u]);
      const float d1 = simd_sum(dp1[u]);
      sc0[u] = (i0 + u < to0) ? d0 : -INFINITY;
      sc1[u] = (i0 + u < to1) ? d1 : -INFINITY;
    }
    const ushort4 v0a = *(const device ushort4*)(v_u + ats[0]);
    const ushort4 v0b = *(const device ushort4*)(v_u + ats[0] + 4u);
    const ushort4 v1a = *(const device ushort4*)(v_u + ats[1]);
    const ushort4 v1b = *(const device ushort4*)(v_u + ats[1] + 4u);
    const ushort4 v2a = *(const device ushort4*)(v_u + ats[2]);
    const ushort4 v2b = *(const device ushort4*)(v_u + ats[2] + 4u);
    const ushort4 v3a = *(const device ushort4*)(v_u + ats[3]);
    const ushort4 v3b = *(const device ushort4*)(v_u + ats[3] + 4u);
    const float pk0 = max(max(top0, max(sc0[0], sc0[1])), max(sc0[2], sc0[3]));
    const float pk1 = max(max(top1, max(sc1[0], sc1[1])), max(sc1[2], sc1[3]));
    const bool run0 = i0 < to0;
    const bool run1 = i0 < to1;
    const float rs0 = (top0 == -INFINITY) ? 0.0f : fast::exp2(top0 - pk0);
    const float rs1 = (top1 == -INFINITY) ? 0.0f : fast::exp2(top1 - pk1);
    const float w00 = (i0 + 0u < to0) ? fast::exp2(sc0[0] - pk0) : 0.0f;
    const float w01 = (i0 + 1u < to0) ? fast::exp2(sc0[1] - pk0) : 0.0f;
    const float w02 = (i0 + 2u < to0) ? fast::exp2(sc0[2] - pk0) : 0.0f;
    const float w03 = (i0 + 3u < to0) ? fast::exp2(sc0[3] - pk0) : 0.0f;
    const float w10 = (i0 + 0u < to1) ? fast::exp2(sc1[0] - pk1) : 0.0f;
    const float w11 = (i0 + 1u < to1) ? fast::exp2(sc1[1] - pk1) : 0.0f;
    const float w12 = (i0 + 2u < to1) ? fast::exp2(sc1[2] - pk1) : 0.0f;
    const float w13 = (i0 + 3u < to1) ? fast::exp2(sc1[3] - pk1) : 0.0f;
    if (run0) {
      mass0 *= rs0; a0 *= rs0; a1 *= rs0;
      mass0 += (w00 + w01) + (w02 + w03);
      top0 = pk0;
    }
    if (run1) {
      mass1 *= rs1; b0 *= rs1; b1 *= rs1;
      mass1 += (w10 + w11) + (w12 + w13);
      top1 = pk1;
    }
    if (run0 && run1) {
      {
        const float4 vf0 = as_type<float4>(uint4(v0a) << 16u);
        const float4 vf1 = as_type<float4>(uint4(v0b) << 16u);
        a0 = fma(w00, vf0, a0); a1 = fma(w00, vf1, a1); b0 = fma(w10, vf0, b0); b1 = fma(w10, vf1, b1);
      }
      {
        const float4 vf0 = as_type<float4>(uint4(v1a) << 16u);
        const float4 vf1 = as_type<float4>(uint4(v1b) << 16u);
        a0 = fma(w01, vf0, a0); a1 = fma(w01, vf1, a1); b0 = fma(w11, vf0, b0); b1 = fma(w11, vf1, b1);
      }
      {
        const float4 vf0 = as_type<float4>(uint4(v2a) << 16u);
        const float4 vf1 = as_type<float4>(uint4(v2b) << 16u);
        a0 = fma(w02, vf0, a0); a1 = fma(w02, vf1, a1); b0 = fma(w12, vf0, b0); b1 = fma(w12, vf1, b1);
      }
      {
        const float4 vf0 = as_type<float4>(uint4(v3a) << 16u);
        const float4 vf1 = as_type<float4>(uint4(v3b) << 16u);
        a0 = fma(w03, vf0, a0); a1 = fma(w03, vf1, a1); b0 = fma(w13, vf0, b0); b1 = fma(w13, vf1, b1);
      }
    } else {
      const float4 vf00 = as_type<float4>(uint4(v0a) << 16u);
      const float4 vf01 = as_type<float4>(uint4(v0b) << 16u);
      const float4 vf10 = as_type<float4>(uint4(v1a) << 16u);
      const float4 vf11 = as_type<float4>(uint4(v1b) << 16u);
      const float4 vf20 = as_type<float4>(uint4(v2a) << 16u);
      const float4 vf21 = as_type<float4>(uint4(v2b) << 16u);
      const float4 vf30 = as_type<float4>(uint4(v3a) << 16u);
      const float4 vf31 = as_type<float4>(uint4(v3b) << 16u);
      if (run0) {
        a0 = fma(w00, vf00, a0); a1 = fma(w00, vf01, a1);
        a0 = fma(w01, vf10, a0); a1 = fma(w01, vf11, a1);
        a0 = fma(w02, vf20, a0); a1 = fma(w02, vf21, a1);
        a0 = fma(w03, vf30, a0); a1 = fma(w03, vf31, a1);
      }
      if (run1) {
        b0 = fma(w10, vf00, b0); b1 = fma(w10, vf01, b1);
        b0 = fma(w11, vf10, b0); b1 = fma(w11, vf11, b1);
        b0 = fma(w12, vf20, b0); b1 = fma(w12, vf21, b1);
        b0 = fma(w13, vf30, b0); b1 = fma(w13, vf31, b1);
      }
    }
  }
  if (blocks == 1u) {
    if (GATE) {
      dory_gate_store_256(O, SIG, SS, q_row0, head, heads, a0, a1, mass0, lane);
      dory_gate_store_256(O, SIG, SS, q_row1, head, heads, b0, b1, mass1, lane);
    } else {
      const float inv0 = precise::divide(1.0f, mass0);
      const float inv1 = precise::divide(1.0f, mass1);
      device bfloat* d0 = O + ((size_t)q_row0 * heads + head) * DH + 8u * lane;
      *(device bfloat4*)d0 = bfloat4(a0 * inv0);
      *(device bfloat4*)(d0 + 4u) = bfloat4(a1 * inv0);
      device bfloat* d1 = O + ((size_t)q_row1 * heads + head) * DH + 8u * lane;
      *(device bfloat4*)d1 = bfloat4(b0 * inv1);
      *(device bfloat4*)(d1 + 4u) = bfloat4(b1 * inv1);
    }
    return;
  }
  if (lane == 0u) {
    PM[slot0] = top0; PL[slot0] = mass0;
    PM[slot1] = top1; PL[slot1] = mass1;
  }
  *(device float4*)(PO + slot0 * DH + 8u * lane) = a0;
  *(device float4*)(PO + slot0 * DH + 8u * lane + 4u) = a1;
  *(device float4*)(PO + slot1 * DH + 8u * lane) = b0;
  *(device float4*)(PO + slot1 * DH + 8u * lane + 4u) = b1;
#else
  dory_decode_vec_core<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0, pos0, heads, groups, ring,
                             window, blocks, chunk, first, scale, part_rows, part_row0, slot_blocks, blk_z, lane);
  dory_decode_vec_core<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row1, pos1, heads, groups, ring,
                             window, blocks, chunk, first, scale, part_rows, part_row1, slot_blocks, blk_z, lane);
#endif
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_r2(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  const uint kv = tg.x;
  const uint r0 = tg.y * 2u;
  if (r0 >= a.rows) return;
  if (r0 + 1u >= a.rows) {
    dory_decode_vec_body(Q, K, V, a, PM, PL, PO, O, head, kv, r0, tg.z, lane);
    return;
  }
  dory_decode_vec_core_r2<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, kv, r0, a.pos + r0, r0, r0 + 1u, a.pos + r0 + 1u, r0 + 1u,
                                 a.heads, a.groups, a.ring, a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, a.blocks, tg.z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_r2_gate(
    const device bfloat* Q [[buffer(0)]],
    const device bfloat* K [[buffer(1)]],
    const device bfloat* V [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device float* PM [[buffer(4)]],
    device float* PL [[buffer(5)]],
    device float* PO [[buffer(6)]],
    device bfloat* O [[buffer(7)]],
    const device float* SIG [[buffer(8)]],
    device float* SS [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  const uint kv = tg.x;
  const uint r0 = tg.y * 2u;
  if (r0 >= a.rows) return;
  if (r0 + 1u >= a.rows) {
    dory_decode_vec_core<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, r0, a.pos + r0, a.heads, a.groups, a.ring,
                               a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, r0, a.blocks, tg.z, lane);
    return;
  }
  dory_decode_vec_core_r2<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, r0, a.pos + r0, r0, r0 + 1u, a.pos + r0 + 1u, r0 + 1u,
                                a.heads, a.groups, a.ring, a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, a.blocks, tg.z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_batch_r2(
    const device bfloat* Q [[buffer(0)]],
    constant dory_vec_batch_args& a [[buffer(1)]],
    constant dory_seg_desc* segs [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device bfloat* O [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint seg_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - seg_idx * a.max_blocks;
  if (seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  const uint r0 = tg.y * 2u;
  if (r0 >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const uint q0 = desc.row_off + r0;
  if (r0 + 1u >= desc.rows) {
    dory_decode_vec_core<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, tg.x, q0, desc.p0 + r0, a.heads, a.groups, desc.ring, a.window,
                                desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, q0, a.max_blocks, blk_z, lane);
    return;
  }
  dory_decode_vec_core_r2<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, tg.x, q0, desc.p0 + r0, q0, q0 + 1u, desc.p0 + r0 + 1u, q0 + 1u,
                                 a.heads, a.groups, desc.ring, a.window, desc.blocks, desc.chunk, desc.first, a.scale,
                                 a.row_stride, a.max_blocks, blk_z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_batch_r2_gate(
    const device bfloat* Q [[buffer(0)]],
    constant dory_vec_batch_args& a [[buffer(1)]],
    constant dory_seg_desc* segs [[buffer(2)]],
    device float* PM [[buffer(3)]],
    device float* PL [[buffer(4)]],
    device float* PO [[buffer(5)]],
    device bfloat* O [[buffer(6)]],
    const device float* SIG [[buffer(7)]],
    device float* SS [[buffer(8)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint g [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint seg_idx = tg.z / a.max_blocks;
  const uint blk_z = tg.z - seg_idx * a.max_blocks;
  if (seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  const uint r0 = tg.y * 2u;
  if (r0 >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const uint q0 = desc.row_off + r0;
  if (r0 + 1u >= desc.rows) {
    dory_decode_vec_core<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, tg.x, q0, desc.p0 + r0, a.heads, a.groups, desc.ring, a.window,
                               desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, q0, a.max_blocks, blk_z, lane);
    return;
  }
  dory_decode_vec_core_r2<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, tg.x, q0, desc.p0 + r0, q0, q0 + 1u, desc.p0 + r0 + 1u, q0 + 1u,
                                a.heads, a.groups, desc.ring, a.window, desc.blocks, desc.chunk, desc.first, a.scale,
                                a.row_stride, a.max_blocks, blk_z, lane);
}
