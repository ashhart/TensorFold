template <bool GATE = false>
inline void dory_merge_vec_core(
    const device float* PM,
    const device float* PL,
    const device float* PO,
    device bfloat* O,
    const device float* SIG,
    device float* SS,
    uint heads,
    uint head,
    uint q_row,
    size_t at,
    uint blocks,
    uint block_stride,
    uint first,
    uint lane) {
  constexpr uint DH = DORY_DH;
  (void)DH;
  const device float* ms = PM + at * block_stride;
  const device float* ls = PL + at * block_stride;
  const uint lane0 = (lane + 32u - first % 32u) % 32u;
  float top = -INFINITY;
  for (uint b = lane0; b < blocks; b += 32u) top = max(top, ms[b]);
  top = simd_max(top);
  float total = 0.0f;
#if DORY_DH == 256
  for (uint b = lane0; b < blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * fast::exp2(ms[b] - top) : 0.0f;
  total = simd_sum(total);
  float4 acc0 = 0.0f, acc1 = 0.0f;
  for (uint b0 = 0u; b0 < blocks; b0 += 32u) {
    const uint bl = b0 + lane;
    const bool live = bl < blocks && ls[bl] > 0.0f;
    const float ev = live ? fast::exp2(ms[bl] - top) : 0.0f;
    const uint lim = min(32u, blocks - b0);
    for (uint u = 0u; u < lim; ++u) {
      if (ls[b0 + u] <= 0.0f) continue;
      const float f = simd_broadcast(ev, ushort(u));
      const device float* po = PO + (at * block_stride + b0 + u) * 256u + 8u * lane;
      acc0 = fma(f, *(const device float4*)po, acc0);
      acc1 = fma(f, *(const device float4*)(po + 4u), acc1);
    }
  }
  const float inv_t = precise::divide(1.0f, total);
  const size_t obase = ((size_t)q_row * heads + head) * 256u + 8u * lane;
  if (GATE) {
    const float4 a0 = float4(bfloat4(acc0 * inv_t));
    const float4 a1 = float4(bfloat4(acc1 * inv_t));
    const float4 s0 = *(const device float4*)(SIG + obase);
    const float4 s1 = *(const device float4*)(SIG + obase + 4u);
    const bfloat4 t0 = bfloat4(a0 * s0);
    const bfloat4 t1 = bfloat4(a1 * s1);
    *(device bfloat4*)(O + obase) = t0;
    *(device bfloat4*)(O + obase + 4u) = t1;
    const float4 f0 = float4(t0), f1 = float4(t1);
    const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                     fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
    const float hss = simd_sum(ss);
    if (lane == 0u) SS[(size_t)q_row * heads + head] = hss;
  } else {
    *(device bfloat4*)(O + obase) = bfloat4(acc0 * inv_t);
    *(device bfloat4*)(O + obase + 4u) = bfloat4(acc1 * inv_t);
  }
#else
  (void)SIG;
  (void)SS;
  for (uint b = lane0; b < blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * precise::exp(ms[b] - top) : 0.0f;
  total = simd_sum(total);
#if DORY_DH >= 32
  constexpr uint PER = DH / 32u;
  float acc[PER];
  for (uint j = 0u; j < PER; ++j) acc[j] = 0.0f;
  for (uint b = 0u; b < blocks; ++b) {
    if (ls[b] <= 0.0f) continue;
    const float f = precise::exp(ms[b] - top);
    for (uint j = 0u; j < PER; ++j) acc[j] += f * PO[(at * block_stride + b) * DH + PER * lane + j];
  }
  for (uint j = 0u; j < PER; ++j) {
    O[((size_t)q_row * heads + head) * DH + PER * lane + j] = bfloat(precise::divide(acc[j], total));
  }
#else
  float acc = 0.0f;
  if (lane < DH) {
    for (uint b = 0u; b < blocks; ++b) {
      if (ls[b] <= 0.0f) continue;
      acc += precise::exp(ms[b] - top) * PO[(at * block_stride + b) * DH + lane];
    }
    O[((size_t)q_row * heads + head) * DH + lane] = bfloat(precise::divide(acc, total));
  }
#endif
#endif
}

// Single-simdgroup (32-thread, 0-TG-mem, 0-barrier) merge across key blocks in exact chronological order.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_merge_vec(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  const size_t at = (size_t)head * a.rows + row;
  dory_merge_vec_core<false>(PM, PL, PO, O, nullptr, nullptr, a.heads, head, row, at, a.blocks, a.blocks, a.first, lane);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_merge_vec_batch(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_batch_args& a [[buffer(3)]],
    constant dory_seg_desc* segs [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, seg_idx = tg.z;
  if (head >= a.heads || seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows || desc.blocks <= 1u) return;
  const uint q_row = desc.row_off + row;
  const size_t at = (size_t)head * a.row_stride + q_row;
  dory_merge_vec_core<false>(PM, PL, PO, O, nullptr, nullptr, a.heads, head, q_row, at, desc.blocks, a.max_blocks, desc.first, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_gate(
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
  const uint row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  dory_decode_vec_core<true>(Q, K, V, PM, PL, PO, O, SIG, SS, head, tg.x, row, a.pos + row, a.heads, a.groups, a.ring,
                             a.window, a.blocks, a.chunk, a.first, a.scale, a.rows, row, a.blocks, tg.z, lane);
}

[[max_total_threads_per_threadgroup(256)]] [[kernel]] void tf_dory_decode_vec_gqa_batch_gate(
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
  const uint row = tg.y;
  if (row >= desc.rows || blk_z >= desc.blocks) return;
  const uint G = a.heads / a.groups;
  const uint head = tg.x * G + g;
  if (head >= a.heads) return;
  const uint q_row = desc.row_off + row;
  dory_decode_vec_core<true>(Q, (const device bfloat*)desc.k_ptr, (const device bfloat*)desc.v_ptr,
                             PM, PL, PO, O, SIG, SS, head, tg.x, q_row, desc.p0 + row, a.heads, a.groups, desc.ring, a.window,
                             desc.blocks, desc.chunk, desc.first, a.scale, a.row_stride, q_row, a.max_blocks, blk_z, lane);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_merge_vec_gate(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    device bfloat* O [[buffer(4)]],
    const device float* SIG [[buffer(5)]],
    device float* SS [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y;
  if (head >= a.heads || row >= a.rows) return;
  const size_t at = (size_t)head * a.rows + row;
  dory_merge_vec_core<true>(PM, PL, PO, O, SIG, SS, a.heads, head, row, at, a.blocks, a.blocks, a.first, lane);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_merge_vec_batch_gate(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_batch_args& a [[buffer(3)]],
    constant dory_seg_desc* segs [[buffer(4)]],
    device bfloat* O [[buffer(5)]],
    const device float* SIG [[buffer(6)]],
    device float* SS [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint head = tg.x, row = tg.y, seg_idx = tg.z;
  if (head >= a.heads || seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows || desc.blocks <= 1u) return;
  const uint q_row = desc.row_off + row;
  const size_t at = (size_t)head * a.row_stride + q_row;
  dory_merge_vec_core<true>(PM, PL, PO, O, SIG, SS, a.heads, head, q_row, at, desc.blocks, a.max_blocks, desc.first, lane);
}

#if DORY_DH == 256
inline float dory_pick_bf8(uint2 p0, uint2 p1, ushort src_lane, uint sub) {
  const uint q0 = simd_shuffle(p0.x, src_lane);
  const uint q1 = simd_shuffle(p0.y, src_lane);
  const uint q2 = simd_shuffle(p1.x, src_lane);
  const uint q3 = simd_shuffle(p1.y, src_lane);
  const uint w = (sub & 4u) ? ((sub & 2u) ? q3 : q2) : ((sub & 2u) ? q1 : q0);
  const bfloat2 pair = as_type<bfloat2>(w);
  return float((sub & 1u) ? pair.y : pair.x);
}

inline void dory_merge_gate_l2_rot_core(
    const device float* PM,
    const device float* PL,
    const device float* PO,
    const device bfloat* O,
    const device float* SIG,
    const device float* SS,
    const device half* o_suh,
    device half* rot_dst,
    uint heads,
    uint head,
    uint q_row,
    size_t at,
    uint blocks,
    uint block_stride,
    uint first,
    float eps,
    uint lane,
    threadgroup float* part) {
  const size_t obase = ((size_t)q_row * heads + head) * 256u + 8u * lane;
  bfloat4 t0, t1;
  if (blocks <= 1u) {
    t0 = *(const device bfloat4*)(O + obase);
    t1 = *(const device bfloat4*)(O + obase + 4u);
    if (lane == 0u) part[head] = SS[(size_t)q_row * heads + head];
  } else {
    const device float* ms = PM + at * block_stride;
    const device float* ls = PL + at * block_stride;
    const uint lane0 = (lane + 32u - first % 32u) % 32u;
    float top = -INFINITY;
    for (uint b = lane0; b < blocks; b += 32u) top = max(top, ms[b]);
    top = simd_max(top);
    float total = 0.0f;
    for (uint b = lane0; b < blocks; b += 32u) total += ls[b] > 0.0f ? ls[b] * fast::exp2(ms[b] - top) : 0.0f;
    total = simd_sum(total);
    float4 acc0 = 0.0f, acc1 = 0.0f;
    for (uint b0 = 0u; b0 < blocks; b0 += 32u) {
      const uint bl = b0 + lane;
      const bool live = bl < blocks && ls[bl] > 0.0f;
      const float ev = live ? fast::exp2(ms[bl] - top) : 0.0f;
      const uint lim = min(32u, blocks - b0);
      for (uint u = 0u; u < lim; ++u) {
        if (ls[b0 + u] <= 0.0f) continue;
        const float f = simd_broadcast(ev, ushort(u));
        const device float* po = PO + (at * block_stride + b0 + u) * 256u + 8u * lane;
        acc0 = fma(f, *(const device float4*)po, acc0);
        acc1 = fma(f, *(const device float4*)(po + 4u), acc1);
      }
    }
    const float inv_t = precise::divide(1.0f, total);
    const float4 a0 = float4(bfloat4(acc0 * inv_t));
    const float4 a1 = float4(bfloat4(acc1 * inv_t));
    const float4 s0 = *(const device float4*)(SIG + obase);
    const float4 s1 = *(const device float4*)(SIG + obase + 4u);
    t0 = bfloat4(a0 * s0);
    t1 = bfloat4(a1 * s1);
    const float4 f0 = float4(t0), f1 = float4(t1);
    const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                     fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
    const float hss = simd_sum(ss);
    if (lane == 0u) part[head] = hss;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(lane < heads ? part[lane] : 0.0f) + eps));
  const uint2 p0 = as_type<uint2>(bfloat4(float4(t0) * inv));
  const uint2 p1 = as_type<uint2>(bfloat4(float4(t1) * inv));
  const uint sub = lane & 7u;
  const uint base_lane = lane >> 3;
  const uint hcol = head * 256u;
  const size_t rbase = (size_t)q_row * (size_t)heads * 256u + hcol;
  const float inv_sqrt128 = 0.08838834764831845f;
  float rv0[4], rv1[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    const uint c1 = 128u + c0;
    rv0[j] = dory_pick_bf8(p0, p1, ushort(base_lane + 4u * j), sub) * float(o_suh[hcol + c0]);
    rv1[j] = dory_pick_bf8(p0, p1, ushort(16u + base_lane + 4u * j), sub) * float(o_suh[hcol + c1]);
  }
  dory_fwht128(rv0, lane);
  dory_fwht128(rv1, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    rot_dst[rbase + c0] = half(rv0[j] * inv_sqrt128);
    rot_dst[rbase + 128u + c0] = half(rv1[j] * inv_sqrt128);
  }
}
#endif

// Fused Split-KV merge + gate + row L2 + o.suh FWHT128 rotation: 1 SG/head (512 thr), 128 B TG, 0-ULP exact.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_merge_gate_l2_rot(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_args& a [[buffer(3)]],
    const device bfloat* O [[buffer(4)]],
    const device float* SIG [[buffer(5)]],
    const device float* SS [[buffer(6)]],
    const device half* o_suh [[buffer(7)]],
    device half* rot_dst [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if DORY_DH == 256
  if (row >= a.rows || head >= a.heads) return;
  threadgroup float part[32];
  const size_t at = (size_t)head * a.rows + row;
  dory_merge_gate_l2_rot_core(PM, PL, PO, O, SIG, SS, o_suh, rot_dst,
                              a.heads, head, row, at, a.blocks, a.blocks, a.first, a.eps, lane, part);
#else
  (void)PM; (void)PL; (void)PO; (void)a; (void)O; (void)SIG; (void)SS; (void)o_suh; (void)rot_dst;
  (void)row; (void)head; (void)lane;
#endif
}

// Batched fused Split-KV merge + gate + row L2 + o.suh FWHT128 rotation across active segments: 128 B TG, 0-ULP...
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_merge_batch_gate_l2_rot(
    const device float* PM [[buffer(0)]],
    const device float* PL [[buffer(1)]],
    const device float* PO [[buffer(2)]],
    constant dory_vec_batch_args& a [[buffer(3)]],
    constant dory_seg_desc* segs [[buffer(4)]],
    const device bfloat* O [[buffer(5)]],
    const device float* SIG [[buffer(6)]],
    const device float* SS [[buffer(7)]],
    const device half* o_suh [[buffer(8)]],
    device half* rot_dst [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if DORY_DH == 256
  const uint row = tg.x, seg_idx = tg.y;
  if (seg_idx >= a.n_segs || head >= a.heads) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows) return;
  threadgroup float part[32];
  const uint q_row = desc.row_off + row;
  const size_t at = (size_t)head * a.row_stride + q_row;
  dory_merge_gate_l2_rot_core(PM, PL, PO, O, SIG, SS, o_suh, rot_dst,
                              a.heads, head, q_row, at, desc.blocks, a.max_blocks, desc.first, a.eps, lane, part);
#else
  (void)PM; (void)PL; (void)PO; (void)a; (void)segs; (void)O; (void)SIG; (void)SS; (void)o_suh; (void)rot_dst;
  (void)tg; (void)head; (void)lane;
#endif
}

#if DORY_DH == 256
inline void dory_decode_vec_gate_l2_rot_core(
    const device bfloat* Q,
    const device bfloat* K,
    const device bfloat* V,
    const device float* SIG,
    const device half* o_suh,
    device half* rot_dst,
    uint pos_base,
    uint heads,
    uint groups,
    uint ring,
    uint window,
    float scale,
    float eps,
    uint head,
    uint kv,
    uint q_row,
    uint local_row,
    uint lane,
    threadgroup float* part) {
  constexpr uint DH = 256u;
  constexpr float kLog2e = 1.44269504089f;
  const uint pos = pos_base + local_row;
  const uint from = (window != 0u && pos + 1u > window) ? (pos + 1u - window) : 0u;
  const uint to = pos + 1u;
  const size_t ld = (size_t)groups * DH;
  const device bfloat* qp = Q + ((size_t)q_row * heads + head) * DH + 8u * lane;
  const float4 q0 = (scale * kLog2e) * float4(*(const device bfloat4*)qp);
  const float4 q1 = (scale * kLog2e) * float4(*(const device bfloat4*)(qp + 4u));
  float4 acc0 = 0.0f, acc1 = 0.0f;
  float top = -INFINITY, mass = 0.0f;
  const size_t kv_off = (size_t)kv * DH + 8u * lane;
  const uint safe_from = ring ? (from % ring) : from;
  uint cur = safe_from;
  for (uint i0 = from; i0 < to; i0 += 4u) {
    size_t ats[4];
    float dp[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const bool live = i0 + u < to;
      const size_t at = (size_t)(live ? cur : safe_from) * ld + kv_off;
      ats[u] = at;
      if (live) {
        cur += 1u;
        if (ring != 0u && cur == ring) cur = 0u;
      }
      dp[u] = dot(q0, float4(*(const device bfloat4*)(K + at))) +
              dot(q1, float4(*(const device bfloat4*)(K + at + 4u)));
    }
    float score[4];
    DORY_UNROLL_4
    for (uint u = 0u; u < 4u; ++u) {
      const float sc = simd_sum(dp[u]);
      score[u] = (i0 + u < to) ? sc : -INFINITY;
    }
    const bfloat4 v0a = *(const device bfloat4*)(V + ats[0]);
    const bfloat4 v0b = *(const device bfloat4*)(V + ats[0] + 4u);
    const bfloat4 v1a = *(const device bfloat4*)(V + ats[1]);
    const bfloat4 v1b = *(const device bfloat4*)(V + ats[1] + 4u);
    const bfloat4 v2a = *(const device bfloat4*)(V + ats[2]);
    const bfloat4 v2b = *(const device bfloat4*)(V + ats[2] + 4u);
    const bfloat4 v3a = *(const device bfloat4*)(V + ats[3]);
    const bfloat4 v3b = *(const device bfloat4*)(V + ats[3] + 4u);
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
    acc0 = fma(w0, float4(v0a), acc0);
    acc1 = fma(w0, float4(v0b), acc1);
    acc0 = fma(w1, float4(v1a), acc0);
    acc1 = fma(w1, float4(v1b), acc1);
    acc0 = fma(w2, float4(v2a), acc0);
    acc1 = fma(w2, float4(v2b), acc1);
    acc0 = fma(w3, float4(v3a), acc0);
    acc1 = fma(w3, float4(v3b), acc1);
    top = peak;
  }
  const float inv_m = precise::divide(1.0f, mass);
  const size_t obase = ((size_t)q_row * heads + head) * DH + 8u * lane;
  const float4 a0 = float4(bfloat4(acc0 * inv_m));
  const float4 a1 = float4(bfloat4(acc1 * inv_m));
  const float4 s0 = *(const device float4*)(SIG + obase);
  const float4 s1 = *(const device float4*)(SIG + obase + 4u);
  const bfloat4 t0 = bfloat4(a0 * s0);
  const bfloat4 t1 = bfloat4(a1 * s1);
  const float4 f0 = float4(t0), f1 = float4(t1);
  const float ss = fma(f0.x, f0.x, fma(f0.y, f0.y, fma(f0.z, f0.z, fma(f0.w, f0.w,
                   fma(f1.x, f1.x, fma(f1.y, f1.y, fma(f1.z, f1.z, f1.w * f1.w)))))));
  const float hss = simd_sum(ss);
  if (lane == 0u) part[head] = hss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(lane < heads ? part[lane] : 0.0f) + eps));
  const uint2 p0 = as_type<uint2>(bfloat4(float4(t0) * inv));
  const uint2 p1 = as_type<uint2>(bfloat4(float4(t1) * inv));
  const uint sub = lane & 7u;
  const uint base_lane = lane >> 3;
  const uint hcol = head * 256u;
  const size_t rbase = (size_t)q_row * (size_t)heads * 256u + hcol;
  const float inv_sqrt128 = 0.08838834764831845f;
  float rv0[4], rv1[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    const uint c1 = 128u + c0;
    rv0[j] = dory_pick_bf8(p0, p1, ushort(base_lane + 4u * j), sub) * float(o_suh[hcol + c0]);
    rv1[j] = dory_pick_bf8(p0, p1, ushort(16u + base_lane + 4u * j), sub) * float(o_suh[hcol + c1]);
  }
  dory_fwht128(rv0, lane);
  dory_fwht128(rv1, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint c0 = lane + 32u * j;
    rot_dst[rbase + c0] = half(rv0[j] * inv_sqrt128);
    rot_dst[rbase + 128u + c0] = half(rv1[j] * inv_sqrt128);
  }
}
#endif

// Batched fused single-block GQA decode attention + gate + row L2 + o.suh FWHT128 rotation: 128 B TG, 0-ULP exact.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_decode_vec_batch_gate_l2_rot(
    const device bfloat* Q [[buffer(0)]],
    constant dory_vec_batch_args& a [[buffer(1)]],
    constant dory_seg_desc* segs [[buffer(2)]],
    const device float* SIG [[buffer(3)]],
    const device half* o_suh [[buffer(4)]],
    device half* rot_dst [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint head [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
#if DORY_DH == 256
  const uint row = tg.x, seg_idx = tg.y;
  if (seg_idx >= a.n_segs || head >= a.heads) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows) return;
  threadgroup float part[32];
  const uint G = a.heads / a.groups;
  const uint q_row = desc.row_off + row;
  dory_decode_vec_gate_l2_rot_core(Q, (const device bfloat*)desc.k_ptr, (const device bfloat*)desc.v_ptr,
                                   SIG, o_suh, rot_dst,
                                   desc.p0, a.heads, a.groups, desc.ring, a.window, a.scale, a.eps,
                                   head, head / G, q_row, row, lane, part);
#else
  (void)Q; (void)a; (void)segs; (void)SIG; (void)o_suh; (void)rot_dst;
  (void)tg; (void)head; (void)lane;
#endif
}

// BF16 linear projections dory_matvec_1 to dory_matvec_32 (core/bf16_matvec.metal).
TF_BF16_MATVECS(dory)

// Dory Metal kernel section.

struct dory_sample_args {
  uint vocab;
  uint mask_words;
  uint pad0;
  uint pad1;
};

struct dory_s_mark {
  uint key;
  uint id;
};

struct dory_s_top {
  uint key;
  uint above;
  uint need;
  uint idcut;
};

constant constexpr dory_s_mark DORY_S_END = { 0u, 0xFFFFFFFFu };
constant constexpr float DORY_S_NEVER = 24.0f;

inline uint dory_s_key(float v) {
  const uint b = as_type<uint>(v);
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

inline float dory_s_val(uint k) {
  const uint b = (k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k;
  return as_type<float>(b);
}
