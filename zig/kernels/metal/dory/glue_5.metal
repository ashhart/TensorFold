// 0-B TG R=4 row-quad vectorized attention partials cutting KV DRAM reads & exp ALU 4x (0-ULP to dory_decode_vec...
template <bool GATE = false>
inline void dory_decode_vec_core_r4(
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
  const uint floor3 = (window != 0u && pos0 + 4u > window) ? (pos0 + 4u - window) : 0u;
  const uint from0 = max(floor0, block * chunk);
  const uint from3 = max(floor3, block * chunk);
  const uint to0 = min(pos0 + 1u, (block + 1u) * chunk);
  const uint to3 = min(pos0 + 4u, (block + 1u) * chunk);
  if (from0 != from3 || from0 >= to0 || to0 != to3) {
    dory_decode_vec_core_r2<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0, pos0, part_row0,
                                  q_row0 + 1u, pos0 + 1u, part_row0 + 1u, heads, groups, ring, window,
                                  blocks, chunk, first, scale, part_rows, slot_blocks, blk_z, lane);
    dory_decode_vec_core_r2<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0 + 2u, pos0 + 2u, part_row0 + 2u,
                                  q_row0 + 3u, pos0 + 3u, part_row0 + 3u, heads, groups, ring, window,
                                  blocks, chunk, first, scale, part_rows, slot_blocks, blk_z, lane);
    return;
  }
  constexpr float kLog2e = 1.44269504089f;
  const float s_log2 = scale * kLog2e;
  const size_t ld = (size_t)groups * DH;
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const device ushort* qu0 = reinterpret_cast<const device ushort*>(Q + ((size_t)(q_row0 + 0u) * heads + head) * DH + 8u * lane);
  const device ushort* qu1 = reinterpret_cast<const device ushort*>(Q + ((size_t)(q_row0 + 1u) * heads + head) * DH + 8u * lane);
  const device ushort* qu2 = reinterpret_cast<const device ushort*>(Q + ((size_t)(q_row0 + 2u) * heads + head) * DH + 8u * lane);
  const device ushort* qu3 = reinterpret_cast<const device ushort*>(Q + ((size_t)(q_row0 + 3u) * heads + head) * DH + 8u * lane);
  const ushort4 q0a = *(const device ushort4*)qu0, q1a = *(const device ushort4*)(qu0 + 4u);
  const ushort4 q0b = *(const device ushort4*)qu1, q1b = *(const device ushort4*)(qu1 + 4u);
  const ushort4 q0c = *(const device ushort4*)qu2, q1c = *(const device ushort4*)(qu2 + 4u);
  const ushort4 q0d = *(const device ushort4*)qu3, q1d = *(const device ushort4*)(qu3 + 4u);
  float4 a0 = 0.0f, a1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  float4 c0 = 0.0f, c1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
  float top0 = -INFINITY, mass0 = 0.0f;
  float top1 = -INFINITY, mass1 = 0.0f;
  float top2 = -INFINITY, mass2 = 0.0f;
  float top3 = -INFINITY, mass3 = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = ring ? (from0 % ring) : from0;
  uint cur = safe_from;
  const uint grp = lane >> 3u;
  const uint sub = lane & 7u;
  for (uint i0 = from0; i0 < to0; i0 += 4u) {
    uint idx0, idx1, idx2, idx3;
    float s00, s01, s02, s03;
    float s10, s11, s12, s13;
    float s20, s21, s22, s23;
    float s30, s31, s32, s33;
    #define DORY_R4_KSTEP(U, IDX, S0, S1, S2, S3) \
      { \
        const bool lv = (i0 + (U)) < to0; \
        IDX = lv ? cur : safe_from; \
        if (lv) { cur += 1u; if (ring != 0u && cur == ring) cur = 0u; } \
        const size_t at = (size_t)(IDX) * ld + kv_off; \
        const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u); \
        const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u); \
        const float d_0 = simd_sum(dot(s_log2 * as_type<float4>(uint4(q0a) << 16u), k0) + dot(s_log2 * as_type<float4>(uint4(q1a) << 16u), k1)); \
        const float d_1 = simd_sum(dot(s_log2 * as_type<float4>(uint4(q0b) << 16u), k0) + dot(s_log2 * as_type<float4>(uint4(q1b) << 16u), k1)); \
        const float d_2 = simd_sum(dot(s_log2 * as_type<float4>(uint4(q0c) << 16u), k0) + dot(s_log2 * as_type<float4>(uint4(q1c) << 16u), k1)); \
        const float d_3 = simd_sum(dot(s_log2 * as_type<float4>(uint4(q0d) << 16u), k0) + dot(s_log2 * as_type<float4>(uint4(q1d) << 16u), k1)); \
        S0 = lv ? d_0 : -INFINITY; \
        S1 = lv ? d_1 : -INFINITY; \
        S2 = lv ? d_2 : -INFINITY; \
        S3 = lv ? d_3 : -INFINITY; \
      }
    DORY_R4_KSTEP(0u, idx0, s00, s10, s20, s30)
    DORY_R4_KSTEP(1u, idx1, s01, s11, s21, s31)
    DORY_R4_KSTEP(2u, idx2, s02, s12, s22, s32)
    DORY_R4_KSTEP(3u, idx3, s03, s13, s23, s33)
    #undef DORY_R4_KSTEP

    const float pk0 = max(max(top0, max(s00, s01)), max(s02, s03));
    const float pk1 = max(max(top1, max(s10, s11)), max(s12, s13));
    const float pk2 = max(max(top2, max(s20, s21)), max(s22, s23));
    const float pk3 = max(max(top3, max(s30, s31)), max(s32, s33));

    const float t_g = (grp == 0u) ? top0 : (grp == 1u) ? top1 : (grp == 2u) ? top2 : top3;
    const float p_g = (grp == 0u) ? pk0  : (grp == 1u) ? pk1  : (grp == 2u) ? pk2  : pk3;
    const float x0_g = (grp == 0u) ? s00 : (grp == 1u) ? s10 : (grp == 2u) ? s20 : s30;
    const float x1_g = (grp == 0u) ? s01 : (grp == 1u) ? s11 : (grp == 2u) ? s21 : s31;
    const float x2_g = (grp == 0u) ? s02 : (grp == 1u) ? s12 : (grp == 2u) ? s22 : s32;
    const float x3_g = (grp == 0u) ? s03 : (grp == 1u) ? s13 : (grp == 2u) ? s23 : s33;
    const float val_g = (sub == 0u) ? t_g : (sub == 1u) ? x0_g : (sub == 2u) ? x1_g : (sub == 3u) ? x2_g : x3_g;
    const float ev = (sub <= 4u) ? fast::exp2(val_g - p_g) : 0.0f;

    const bool l0 = (i0 + 0u) < to0;
    const bool l1 = (i0 + 1u) < to0;
    const bool l2 = (i0 + 2u) < to0;
    const bool l3 = (i0 + 3u) < to0;

    {
      const float rs0 = (top0 == -INFINITY) ? 0.0f : simd_broadcast(ev, 0u);
      const float rs1 = (top1 == -INFINITY) ? 0.0f : simd_broadcast(ev, 8u);
      const float rs2 = (top2 == -INFINITY) ? 0.0f : simd_broadcast(ev, 16u);
      const float rs3 = (top3 == -INFINITY) ? 0.0f : simd_broadcast(ev, 24u);
      mass0 *= rs0; a0 *= rs0; a1 *= rs0; top0 = pk0;
      mass1 *= rs1; b0 *= rs1; b1 *= rs1; top1 = pk1;
      mass2 *= rs2; c0 *= rs2; c1 *= rs2; top2 = pk2;
      mass3 *= rs3; d0 *= rs3; d1 *= rs3; top3 = pk3;
    }

    const float w00 = l0 ? simd_broadcast(ev, 1u) : 0.0f;
    const float w01 = l1 ? simd_broadcast(ev, 2u) : 0.0f;
    const float w02 = l2 ? simd_broadcast(ev, 3u) : 0.0f;
    const float w03 = l3 ? simd_broadcast(ev, 4u) : 0.0f;
    const float w10 = l0 ? simd_broadcast(ev, 9u) : 0.0f;
    const float w11 = l1 ? simd_broadcast(ev, 10u) : 0.0f;
    const float w12 = l2 ? simd_broadcast(ev, 11u) : 0.0f;
    const float w13 = l3 ? simd_broadcast(ev, 12u) : 0.0f;
    const float w20 = l0 ? simd_broadcast(ev, 17u) : 0.0f;
    const float w21 = l1 ? simd_broadcast(ev, 18u) : 0.0f;
    const float w22 = l2 ? simd_broadcast(ev, 19u) : 0.0f;
    const float w23 = l3 ? simd_broadcast(ev, 20u) : 0.0f;
    const float w30 = l0 ? simd_broadcast(ev, 25u) : 0.0f;
    const float w31 = l1 ? simd_broadcast(ev, 26u) : 0.0f;
    const float w32 = l2 ? simd_broadcast(ev, 27u) : 0.0f;
    const float w33 = l3 ? simd_broadcast(ev, 28u) : 0.0f;
    mass0 += (w00 + w01) + (w02 + w03);
    mass1 += (w10 + w11) + (w12 + w13);
    mass2 += (w20 + w21) + (w22 + w23);
    mass3 += (w30 + w31) + (w32 + w33);

    #define DORY_R4_VSTEP(IDX, W0, W1, W2, W3) \
      { \
        const size_t at = (size_t)(IDX) * ld + kv_off; \
        const float4 v0 = as_type<float4>(uint4(*(const device ushort4*)(v_u + at)) << 16u); \
        const float4 v1 = as_type<float4>(uint4(*(const device ushort4*)(v_u + at + 4u)) << 16u); \
        a0 = fma(W0, v0, a0); a1 = fma(W0, v1, a1); \
        b0 = fma(W1, v0, b0); b1 = fma(W1, v1, b1); \
        c0 = fma(W2, v0, c0); c1 = fma(W2, v1, c1); \
        d0 = fma(W3, v0, d0); d1 = fma(W3, v1, d1); \
      }
    DORY_R4_VSTEP(idx0, w00, w10, w20, w30)
    DORY_R4_VSTEP(idx1, w01, w11, w21, w31)
    DORY_R4_VSTEP(idx2, w02, w12, w22, w32)
    DORY_R4_VSTEP(idx3, w03, w13, w23, w33)
    #undef DORY_R4_VSTEP
  }
  if (blocks == 1u) {
    if (GATE) {
      dory_gate_store_256(O, SIG, SS, q_row0 + 0u, head, heads, a0, a1, mass0, lane);
      dory_gate_store_256(O, SIG, SS, q_row0 + 1u, head, heads, b0, b1, mass1, lane);
      dory_gate_store_256(O, SIG, SS, q_row0 + 2u, head, heads, c0, c1, mass2, lane);
      dory_gate_store_256(O, SIG, SS, q_row0 + 3u, head, heads, d0, d1, mass3, lane);
    } else {
      #define DORY_R4_OUT(ROFF, V0, V1, MS) \
        { \
          const float inv_m = precise::divide(1.0f, MS); \
          device bfloat* dst = O + ((size_t)(q_row0 + (ROFF)) * heads + head) * DH + 8u * lane; \
          *(device bfloat4*)dst = bfloat4((V0) * inv_m); \
          *(device bfloat4*)(dst + 4u) = bfloat4((V1) * inv_m); \
        }
      DORY_R4_OUT(0u, a0, a1, mass0)
      DORY_R4_OUT(1u, b0, b1, mass1)
      DORY_R4_OUT(2u, c0, c1, mass2)
      DORY_R4_OUT(3u, d0, d1, mass3)
      #undef DORY_R4_OUT
    }
    return;
  }
  #define DORY_R4_PART(ROFF, V0, V1, TP, MS) \
    { \
      const size_t slot = ((size_t)head * part_rows + (part_row0 + (ROFF))) * slot_blocks + blk_z; \
      if (lane == 0u) { PM[slot] = TP; PL[slot] = MS; } \
      *(device float4*)(PO + slot * DH + 8u * lane) = V0; \
      *(device float4*)(PO + slot * DH + 8u * lane + 4u) = V1; \
    }
  DORY_R4_PART(0u, a0, a1, top0, mass0)
  DORY_R4_PART(1u, b0, b1, top1, mass1)
  DORY_R4_PART(2u, c0, c1, top2, mass2)
  DORY_R4_PART(3u, d0, d1, top3, mass3)
  #undef DORY_R4_PART
#else
  dory_decode_vec_core_r2<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0, pos0, part_row0,
                                q_row0 + 1u, pos0 + 1u, part_row0 + 1u, heads, groups, ring, window,
                                blocks, chunk, first, scale, part_rows, slot_blocks, blk_z, lane);
  dory_decode_vec_core_r2<GATE>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, q_row0 + 2u, pos0 + 2u, part_row0 + 2u,
                                q_row0 + 3u, pos0 + 3u, part_row0 + 3u, heads, groups, ring, window,
                                blocks, chunk, first, scale, part_rows, slot_blocks, blk_z, lane);
#endif
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_r4(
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
  const uint r0 = tg.y * 4u;
  if (r0 >= a.rows) return;
  if (r0 + 4u <= a.rows) {
    dory_decode_vec_core_r4<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, kv, r0, a.pos + r0, r0,
                                   a.heads, a.groups, a.ring, a.window, a.blocks, a.chunk, a.first, a.scale,
                                   a.rows, a.blocks, tg.z, lane);
    return;
  }
  for (uint r = r0; r < a.rows; ++r) {
    dory_decode_vec_body(Q, K, V, a, PM, PL, PO, O, head, kv, r, tg.z, lane);
  }
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_r4_gate(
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
  const uint r0 = tg.y * 4u;
  if (r0 >= a.rows) return;
  if (r0 + 4u <= a.rows) {
    dory_decode_vec_core_r4<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, r0, a.pos + r0, r0,
                                  a.heads, a.groups, a.ring, a.window, a.blocks, a.chunk, a.first, a.scale,
                                  a.rows, a.blocks, tg.z, lane);
    return;
  }
  for (uint r = r0; r < a.rows; ++r) {
    dory_decode_vec_core<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, kv, r, a.pos + r, a.heads, a.groups, a.ring,
                               a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, r, a.blocks, tg.z, lane);
  }
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_batch_r4(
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
  const uint r0 = tg.y * 4u;
  if (r0 >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const uint q0 = desc.row_off + r0;
  if (r0 + 4u <= desc.rows) {
    dory_decode_vec_core_r4<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, tg.x, q0, desc.p0 + r0, q0,
                                   a.heads, a.groups, desc.ring, a.window, desc.blocks, desc.chunk, desc.first, a.scale,
                                   a.row_stride, a.max_blocks, blk_z, lane);
    return;
  }
  for (uint r = r0; r < desc.rows; ++r) {
    const uint qr = desc.row_off + r;
    dory_decode_vec_core<false>(Q, K, V, PM, PL, PO, O, nullptr, nullptr, head, tg.x, qr, desc.p0 + r, a.heads, a.groups, desc.ring, a.window,
                                desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, qr, a.max_blocks, blk_z, lane);
  }
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_batch_r4_gate(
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
  const uint r0 = tg.y * 4u;
  if (r0 >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const device bfloat* K = (const device bfloat*)desc.k_ptr;
  const device bfloat* V = (const device bfloat*)desc.v_ptr;
  const uint q0 = desc.row_off + r0;
  if (r0 + 4u <= desc.rows) {
    dory_decode_vec_core_r4<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, tg.x, q0, desc.p0 + r0, q0,
                                  a.heads, a.groups, desc.ring, a.window, desc.blocks, desc.chunk, desc.first, a.scale,
                                  a.row_stride, a.max_blocks, blk_z, lane);
    return;
  }
  for (uint r = r0; r < desc.rows; ++r) {
    const uint qr = desc.row_off + r;
    dory_decode_vec_core<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, tg.x, qr, desc.p0 + r, a.heads, a.groups, desc.ring, a.window,
                               desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, qr, a.max_blocks, blk_z, lane);
  }
}

// Fused single-block decode_vec_gqa + EXL3 rot_gate_rot for 1..8 segments (verify m=48..128 on high-core).
[[max_total_threads_per_threadgroup(512)]] [[kernel]] void tf_dory_exl3_attn_gate_rot(
    const device bfloat* QN [[buffer(0)]],
    const device float* sums_g [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device float* sg_scale [[buffer(3)]],
    const device half* o_suh [[buffer(4)]],
    device half* rot_dst [[buffer(5)]],
    constant dory_fused_attn_gate_args& a [[buffer(6)]],
    const device bfloat* kv0 [[buffer(7)]],
    const device bfloat* kv1 [[buffer(8)]],
    const device bfloat* kv2 [[buffer(9)]],
    const device bfloat* kv3 [[buffer(10)]],
    const device bfloat* kv4 [[buffer(11)]],
    const device bfloat* kv5 [[buffer(12)]],
    const device bfloat* kv6 [[buffer(13)]],
    const device bfloat* kv7 [[buffer(14)]],
    uint sum_row [[threadgroup_position_in_grid]],
    uint h [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if DORY_DH == 256
  if (sum_row >= a.total_rows || h >= a.heads) return;
  alignas(16) threadgroup union { bfloat bf[4096]; float f[32]; } sh_mem;
  threadgroup bfloat* sh = sh_mem.bf;
  const float inv_sqrt128 = 0.08838834764831845f;
  constexpr float kLog2e = 1.44269504089f;
  const float s_log2 = a.scale * kLog2e;
  const uint heads = a.heads;
  const uint kv_heads = a.kv_heads;
  const uint qd = heads * 256u;
  const uint kvd = kv_heads * 256u;
  const size_t prows = (a.plane_rows != 0u) ? (size_t)a.plane_rows : (size_t)a.total_rows;
  const size_t qplane = prows * qd;
  const uint split_k = a.split_k;

  uint s = 0u;
  for (; s + 1u < a.n_segs; ++s) {
    if (sum_row < a.row_off[s] + a.rows[s]) break;
  }
  const uint local_row = sum_row - a.row_off[s];
  const uint pos = a.pos[s] + local_row;
  const uint seg_ring = a.ring[s];
  const device bfloat* K = (s == 0u) ? kv0 : (s == 1u) ? kv1 : (s == 2u) ? kv2 : (s == 3u) ? kv3 :
                           (s == 4u) ? kv4 : (s == 5u) ? kv5 : (s == 6u) ? kv6 : kv7;
  const device bfloat* V = K + a.v_elem_off[s];

  const uint kv = h / (heads / kv_heads);
  const uint floor_k = (a.window != 0u && pos + 1u > a.window) ? (pos + 1u - a.window) : 0u;
  const uint from = max(floor_k, a.first[s] * a.chunk[s]);
  const uint to = min(pos + 1u, (a.first[s] + 1u) * a.chunk[s]);
  const device ushort* q_u = reinterpret_cast<const device ushort*>(QN + ((size_t)sum_row * heads + h) * 256u + 8u * lane);
  const device ushort* k_u = reinterpret_cast<const device ushort*>(K);
  const device ushort* v_u = reinterpret_cast<const device ushort*>(V);
  const float4 q0 = s_log2 * as_type<float4>(uint4(*(const device ushort4*)q_u) << 16u);
  const float4 q1 = s_log2 * as_type<float4>(uint4(*(const device ushort4*)(q_u + 4u)) << 16u);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  const size_t kv_off = (size_t)kv * 256u + 8u * lane;
  const uint safe_from = seg_ring ? (from % seg_ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    float dp[4];
    size_t ats[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * kvd + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (seg_ring != 0u && cur == seg_ring) cur = 0u;
      }
      const float4 k0 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at)) << 16u);
      const float4 k1 = as_type<float4>(uint4(*(const device ushort4*)(k_u + at + 4u)) << 16u);
      dp[u] = dot(q0, k0) + dot(q1, k1);
    }
    float score[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      score[u] = (i0 + u < to) ? simd_sum(dp[u]) : -INFINITY;
    }
    const ushort4 v0a = *(const device ushort4*)(v_u + ats[0]);
    const ushort4 v0b = *(const device ushort4*)(v_u + ats[0] + 4u);
    const ushort4 v1a = *(const device ushort4*)(v_u + ats[1]);
    const ushort4 v1b = *(const device ushort4*)(v_u + ats[1] + 4u);
    const ushort4 v2a = *(const device ushort4*)(v_u + ats[2]);
    const ushort4 v2b = *(const device ushort4*)(v_u + ats[2] + 4u);
    const ushort4 v3a = *(const device ushort4*)(v_u + ats[3]);
    const ushort4 v3b = *(const device ushort4*)(v_u + ats[3] + 4u);
    const float peak = max(max(top, max(score[0], score[1])), max(score[2], score[3]));
    const float rescale = (top == -INFINITY) ? 0.0f : fast::exp2(top - peak);
    mass *= rescale;
    acc0 *= rescale;
    acc1 *= rescale;
    const float w0 = (i0 + 0u < to) ? fast::exp2(score[0] - peak) : 0.0f;
    const float w1 = (i0 + 1u < to) ? fast::exp2(score[1] - peak) : 0.0f;
    const float w2 = (i0 + 2u < to) ? fast::exp2(score[2] - peak) : 0.0f;
    const float w3 = (i0 + 3u < to) ? fast::exp2(score[3] - peak) : 0.0f;
    mass += (w0 + w1) + (w2 + w3);
    acc0 = fma(w0, as_type<float4>(uint4(v0a) << 16u), acc0);
    acc1 = fma(w0, as_type<float4>(uint4(v0b) << 16u), acc1);
    acc0 = fma(w1, as_type<float4>(uint4(v1a) << 16u), acc0);
    acc1 = fma(w1, as_type<float4>(uint4(v1b) << 16u), acc1);
    acc0 = fma(w2, as_type<float4>(uint4(v2a) << 16u), acc0);
    acc1 = fma(w2, as_type<float4>(uint4(v2b) << 16u), acc1);
    acc0 = fma(w3, as_type<float4>(uint4(v3a) << 16u), acc0);
    acc1 = fma(w3, as_type<float4>(uint4(v3b) << 16u), acc1);
    top = peak;
  }

  const float inv_m = precise::divide(1.0f, mass);
  threadgroup bfloat* att_h = sh + h * 256u;
  *(threadgroup bfloat4*)(att_h + 8u * lane) = bfloat4(acc0 * inv_m);
  *(threadgroup bfloat4*)(att_h + 8u * lane + 4u) = bfloat4(acc1 * inv_m);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const size_t row_base = (size_t)sum_row * qd;
  const uint c0 = h * 256u;
  const uint c1 = c0 + 128u;
  const device float* sg_base = sums_g + row_base;
  float gv0[4], gv1[4];
  dory_sk_load4(gv0, sg_base + c0 + lane, qplane, split_k);
  dory_sk_load4(gv1, sg_base + c1 + lane, qplane, split_k);
  dory_fwht128(gv0, lane);
  dory_fwht128(gv1, lane);
  float tv0[4], tv1[4];
  float sum0 = 0.0f, sum1 = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const uint col0 = c0 + d;
    const float g_bf0 = float(bfloat((gv0[j] * inv_sqrt128) * float(svg[col0])));
    const float sig0 = precise::divide(1.0f, 1.0f + precise::exp(-(g_bf0 * sg_scale[col0])));
    tv0[j] = float(bfloat(float(att_h[d]) * sig0));
    sum0 = fma(tv0[j], tv0[j], sum0);
    const uint col1 = c1 + d;
    const float g_bf1 = float(bfloat((gv1[j] * inv_sqrt128) * float(svg[col1])));
    const float sig1 = precise::divide(1.0f, 1.0f + precise::exp(-(g_bf1 * sg_scale[col1])));
    tv1[j] = float(bfloat(float(att_h[d + 128u]) * sig1));
    sum1 = fma(tv1[j], tv1[j], sum1);
  }
  const float ps0 = simd_sum(sum0);
  const float ps1 = simd_sum(sum1);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  threadgroup float* part = sh_mem.f;
  if (lane == 0u) {
    part[2u * h] = ps0;
    part[2u * h + 1u] = ps1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_chunks = 2u * heads;
  const float total = simd_sum(lane < n_chunks ? part[lane] : 0.0f);
  const float inv = precise::divide(1.0f, precise::sqrt(total + a.eps));

  float rv0[4], rv1[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    rv0[j] = float(bfloat(tv0[j] * inv)) * float(o_suh[c0 + d]);
    rv1[j] = float(bfloat(tv1[j] * inv)) * float(o_suh[c1 + d]);
  }
  dory_fwht128(rv0, lane);
  dory_fwht128(rv1, lane);
  device half* rdst = rot_dst + row_base;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    rdst[c0 + d] = half(rv0[j] * inv_sqrt128);
    rdst[c1 + d] = half(rv1[j] * inv_sqrt128);
  }
#else
  (void)QN; (void)sums_g; (void)svg; (void)sg_scale; (void)o_suh; (void)rot_dst; (void)a;
  (void)kv0; (void)kv1; (void)kv2; (void)kv3; (void)kv4; (void)kv5; (void)kv6; (void)kv7;
  (void)sum_row; (void)h; (void)lane;
#endif
}
