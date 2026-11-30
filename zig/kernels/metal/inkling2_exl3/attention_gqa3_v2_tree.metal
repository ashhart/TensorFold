// R=2 GQA3 V2 decode direct4/tree-verify kernels (<=6.2KB TG, 0-ULP).

// 6.23 KB TG 4-SG R=2 wave-folded 0-ULP direct4 core: aliases tg_o across row 0 and row 1 to keep registers lean.
inline void v2d_direct4_pair(const device bfloat* q, const device bfloat* kc, const device bfloat* vc,
                             const device bfloat* tab, const device bfloat* sink, const device bfloat* gate,
                             device bfloat* out, const device int* rpos, uint ring, uint r0, uint has_r1,
                             uint kvh, constant InkV2dAttnArgs& a, uint sg, uint lane,
                             threadgroup float (&tg_o)[4][3][V2D_D], threadgroup float2 (&tg_ml)[4][3],
                             threadgroup float2 (&tg_xy)[4][3], threadgroup float2 (&tg_acc_ml)[2][3]) {
  const uint pos0 = uint(rpos[r0]);
  if (has_r1 == 0u) {
    v2d_direct4_r1(q, kc, vc, tab, sink, gate, out, pos0, ring, r0, kvh, a, sg, lane, tg_o, tg_ml, tg_xy, tg_acc_ml);
    return;
  }
  const uint r1 = r0 + 1u;
  const uint pos1 = uint(rpos[r1]);
  const uint chunk0 = a.chunk ? a.chunk : v2d_decode_chunk(pos0, a.chunks, a.chunk_max);
  const uint chunk1 = a.chunk ? a.chunk : v2d_decode_chunk(pos1, a.chunks, a.chunk_max);
  const uint lo0 = a.window && pos0 + 1u > a.window ? pos0 + 1u - a.window : 0u;
  const uint lo1 = a.window && pos1 + 1u > a.window ? pos1 + 1u - a.window : 0u;
  const uint first0 = a.window ? lo0 / chunk0 : a.c0;
  const uint first1 = a.window ? lo1 / chunk1 : a.c0;
  if (chunk0 != chunk1 || first0 != first1) {
    v2d_direct4_r1(q, kc, vc, tab, sink, gate, out, pos0, ring, r0, kvh, a, sg, lane, tg_o, tg_ml, tg_xy, tg_acc_ml);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    v2d_direct4_r1(q, kc, vc, tab, sink, gate, out, pos1, ring, r1, kvh, a, sg, lane, tg_o, tg_ml, tg_xy, tg_acc_ml);
    return;
  }
  const uint n_chk0 = pos0 / chunk0 - first0 + 1u;
  const uint n_chk1 = pos1 / chunk1 - first1 + 1u;
  const uint n_max = max(n_chk0, n_chk1);
  const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
  const size_t prow1 = size_t(r1) * a.heads + size_t(kvh) * 3u;
  const uint d = sg * 32u + lane;
  float4 q0[3], q1[3];
  for (uint g = 0u; g < 3u; ++g) {
    q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2D_D + lane * 4u));
    q1[g] = float4(*(const device bfloat4*)(q + (prow1 + g) * V2D_D + lane * 4u));
  }
  if (d < 6u) tg_acc_ml[d >= 3u ? 1u : 0u][d >= 3u ? (d - 3u) : d] = float2(-INFINITY, 0.0f);
  float oo0[3] = { 0.0f, 0.0f, 0.0f };
  float oo1[3] = { 0.0f, 0.0f, 0.0f };
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint wave = 0u; wave < n_max; wave += 4u) {
    const uint c_off = wave + sg;
    const bool v0 = c_off < n_chk0;
    const bool v1 = c_off < n_chk1;
    const uint c = first0 + c_off;
    float4 acc0[3], acc1[3];
    float top_l = -INFINITY, tot_l = 0.0f;
    if (v0 && v1) {
      const uint from0 = max(lo0, c * chunk0), to0 = min(pos0 + 1u, (c + 1u) * chunk0);
      const uint from1 = max(lo1, c * chunk0), to1 = min(pos1 + 1u, (c + 1u) * chunk0);
      v2d_accum_pair(kc, vc, tab, q0, q1, pos0, pos1, ring, prow0, prow1, kvh, from0, to0, from1, to1,
                     a.scale, lane, top_l, tot_l, acc0, acc1);
    } else if (v0) {
      const uint from0 = max(lo0, c * chunk0), to0 = min(pos0 + 1u, (c + 1u) * chunk0);
      v2d_accum_r1(kc, vc, tab, q0, pos0, ring, prow0, kvh, from0, to0, a.scale, lane, top_l, tot_l, acc0);
    } else if (v1) {
      const uint from1 = max(lo1, c * chunk0), to1 = min(pos1 + 1u, (c + 1u) * chunk0);
      v2d_accum_r1(kc, vc, tab, q1, pos1, ring, prow1, kvh, from1, to1, a.scale, lane, top_l, tot_l, acc1);
    }
    const uint take0 = (wave < n_chk0) ? min(4u, n_chk0 - wave) : 0u;
    if (take0 > 0u) {
      if (v0) {
        if (lane < 3u) tg_ml[sg][lane] = float2(top_l, tot_l);
        for (uint g = 0u; g < 3u; ++g) *(threadgroup float4*)(&tg_o[sg][g][lane * 4u]) = acc0[g];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d < 3u) {
        float mm = tg_acc_ml[0][d].x, ll = tg_acc_ml[0][d].y;
        for (uint s = 0u; s < take0; ++s) {
          const float2 ml = tg_ml[s][d];
          const float mn = max(mm, ml.x);
          const float x = precise::exp2(mm - mn), y = precise::exp2(ml.x - mn);
          ll = ll * x + ml.y * y;
          mm = mn;
          tg_xy[s][d] = float2(x, y);
        }
        tg_acc_ml[0][d] = float2(mm, ll);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint s = 0u; s < take0; ++s) {
        for (uint g = 0u; g < 3u; ++g) {
          const float2 xy = tg_xy[s][g];
          oo0[g] = oo0[g] * xy.x + tg_o[s][g][d] * xy.y;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint take1 = (wave < n_chk1) ? min(4u, n_chk1 - wave) : 0u;
    if (take1 > 0u) {
      if (v1) {
        if (v0) {
          if (lane >= 3u && lane < 6u) tg_ml[sg][lane - 3u] = float2(top_l, tot_l);
        } else {
          if (lane < 3u) tg_ml[sg][lane] = float2(top_l, tot_l);
        }
        for (uint g = 0u; g < 3u; ++g) *(threadgroup float4*)(&tg_o[sg][g][lane * 4u]) = acc1[g];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (d < 3u) {
        float mm = tg_acc_ml[1][d].x, ll = tg_acc_ml[1][d].y;
        for (uint s = 0u; s < take1; ++s) {
          const float2 ml = tg_ml[s][d];
          const float mn = max(mm, ml.x);
          const float x = precise::exp2(mm - mn), y = precise::exp2(ml.x - mn);
          ll = ll * x + ml.y * y;
          mm = mn;
          tg_xy[s][d] = float2(x, y);
        }
        tg_acc_ml[1][d] = float2(mm, ll);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint s = 0u; s < take1; ++s) {
        for (uint g = 0u; g < 3u; ++g) {
          const float2 xy = tg_xy[s][g];
          oo1[g] = oo1[g] * xy.x + tg_o[s][g][d] * xy.y;
        }
      }
      if (wave + 4u < n_max) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  for (uint g = 0u; g < 3u; ++g) {
    const size_t rh0 = prow0 + g;
    const float2 m0 = tg_acc_ml[0][g];
    const float sk0 = float(sink[rh0]) * V2D_LOG2E, mf0 = max(m0.x, sk0), a0 = precise::exp2(m0.x - mf0);
    const float y0 = oo0[g] * a0 / (m0.y * a0 + precise::exp2(sk0 - mf0));
    const float gv0 = float(gate[rh0 * V2D_D + d]);
    out[rh0 * V2D_D + d] = bfloat(y0 * (1.0f / (1.0f + precise::exp(-gv0))));
    const size_t rh1 = prow1 + g;
    const float2 m1 = tg_acc_ml[1][g];
    const float sk1 = float(sink[rh1]) * V2D_LOG2E, mf1 = max(m1.x, sk1), a1 = precise::exp2(m1.x - mf1);
    const float y1 = oo1[g] * a1 / (m1.y * a1 + precise::exp2(sk1 - mf1));
    const float gv1 = float(gate[rh1 * V2D_D + d]);
    out[rh1 * V2D_D + d] = bfloat(y1 * (1.0f / (1.0f + precise::exp(-gv1))));
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_gqa3_v2_direct1(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkV2dSeg* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], device bfloat* out [[buffer(9)]],
    constant InkV2dAttnArgs& a [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint pair_idx = tg / a.kv_heads, kvh = tg % a.kv_heads;
  const uint r0 = pair_idx * 2u;
  if (r0 >= a.rows) return;
  const int seg0 = rseg[r0];
  const uint has_r1 = (r0 + 1u < a.rows && rseg[r0 + 1u] == seg0) ? 1u : 0u;
  const InkV2dSeg s = segs[seg0];
  v2d_direct1_pair(q, kc + s.off, vc + s.off, tab, sink, gate, out, rpos, a.ring, r0, has_r1, kvh, a, lane);
  if (r0 + 1u < a.rows && has_r1 == 0u) {
    const InkV2dSeg s1 = segs[rseg[r0 + 1u]];
    v2d_direct1_r1(q, kc + s1.off, vc + s1.off, tab, sink, gate, out, uint(rpos[r0 + 1u]), a.ring, r0 + 1u, kvh, a, lane);
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_gqa3_v2_batched_direct1(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkV2dBatchedSeg* segs [[buffer(2)]], constant InkV2dRowPair* pairs [[buffer(3)]],
    const device bfloat* sink [[buffer(4)]], const device bfloat* gate [[buffer(5)]],
    const device int* rpos [[buffer(6)]], device bfloat* out [[buffer(7)]],
    constant InkV2dAttnArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint pair_idx = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (pair_idx >= a.rows) return;
  const InkV2dRowPair rp = pairs[pair_idx];
  const InkV2dBatchedSeg bseg = segs[rp.seg_idx];
  v2d_direct1_pair(q, (const device bfloat*)bseg.k_cache, (const device bfloat*)bseg.v_cache,
                   tab, sink, gate, out, rpos, bseg.ring, rp.r0, rp.has_r1, kvh, a, lane);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_gqa3_v2_direct4(const device bfloat* q [[buffer(0)]], const device bfloat* kc [[buffer(1)]],
    const device bfloat* vc [[buffer(2)]], const device bfloat* tab [[buffer(3)]],
    const device InkV2dSeg* segs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], const device int* rpos [[buffer(7)]],
    const device int* rseg [[buffer(8)]], device bfloat* out [[buffer(9)]],
    constant InkV2dAttnArgs& a [[buffer(10)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float tg_o[4][3][V2D_D];
  threadgroup float2 tg_ml[4][3];
  threadgroup float2 tg_xy[4][3];
  threadgroup float2 tg_acc_ml[2][3];
  const uint pair_idx = tg / a.kv_heads, kvh = tg % a.kv_heads;
  const uint r0 = pair_idx * 2u;
  if (r0 >= a.rows) return;
  const int seg0 = rseg[r0];
  const uint has_r1 = (r0 + 1u < a.rows && rseg[r0 + 1u] == seg0) ? 1u : 0u;
  const InkV2dSeg s = segs[seg0];
  v2d_direct4_pair(q, kc + s.off, vc + s.off, tab, sink, gate, out, rpos, a.ring, r0, has_r1, kvh, a, sg, lane,
                   tg_o, tg_ml, tg_xy, tg_acc_ml);
  if (r0 + 1u < a.rows && has_r1 == 0u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const InkV2dSeg s1 = segs[rseg[r0 + 1u]];
    v2d_direct4_r1(q, kc + s1.off, vc + s1.off, tab, sink, gate, out, uint(rpos[r0 + 1u]), a.ring, r0 + 1u, kvh, a, sg, lane,
                   tg_o, tg_ml, tg_xy, tg_acc_ml);
  }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void tf_ink2_attn_gqa3_v2_batched_direct4(const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    constant InkV2dBatchedSeg* segs [[buffer(2)]], constant InkV2dRowPair* pairs [[buffer(3)]],
    const device bfloat* sink [[buffer(4)]], const device bfloat* gate [[buffer(5)]],
    const device int* rpos [[buffer(6)]], device bfloat* out [[buffer(7)]],
    constant InkV2dAttnArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  alignas(16) threadgroup float tg_o[4][3][V2D_D];
  threadgroup float2 tg_ml[4][3];
  threadgroup float2 tg_xy[4][3];
  threadgroup float2 tg_acc_ml[2][3];
  const uint pair_idx = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (pair_idx >= a.rows) return;
  const InkV2dRowPair rp = pairs[pair_idx];
  const InkV2dBatchedSeg bseg = segs[rp.seg_idx];
  v2d_direct4_pair(q, (const device bfloat*)bseg.k_cache, (const device bfloat*)bseg.v_cache,
                   tab, sink, gate, out, rpos, bseg.ring, rp.r0, rp.has_r1, kvh, a, sg, lane,
                   tg_o, tg_ml, tg_xy, tg_acc_ml);
}

// Single-row tree-verify chunk accumulation (3-lane SFU, 2x-unrolled wrap-free prefix loop + tree ancestor tail).
inline void v2d_tree_accum_r1(const device bfloat* kc, const device bfloat* vc, const device bfloat* tab,
                              const device InkV2dTreeSeg& tseg, const thread float4 (&qv)[3],
                              uint local_r, uint pos, uint ring, size_t prow, uint kvh,
                              uint from, uint to, float scale, uint lane,
                              thread float& top_l, thread float& tot_l, thread float4 (&acc)[3]) {
  const uint pfx_to = min(to, tseg.base_pos);
  if (from < pfx_to) {
    v2d_accum_r1(kc, vc, tab, qv, pos, ring, prow, kvh, from, pfx_to, scale, lane, top_l, tot_l, acc);
  } else {
    acc[0] = float4(0.0f); acc[1] = float4(0.0f); acc[2] = float4(0.0f);
    top_l = -INFINITY; tot_l = 0.0f;
  }
  const size_t head = size_t(kvh) * ring * V2D_D;
  const uint tree_from = max(from, tseg.base_pos);
  for (uint kp = tree_from; kp < to; ++kp) {
    const uint anc = uint(tseg.anc_row[local_r][kp - tseg.base_pos]);
    const uint phys = (tseg.base_pos + anc) % ring;
    const size_t at = head + size_t(phys) * V2D_D + lane * 4u;
    v2d_step1_r0(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 qv, tab, prow, pos - kp, scale, lane, top_l, tot_l, acc);
  }
}

// Two-row tree-verify chunk accumulation sharing every prefix K/V load in [0, base_pos) (6-lane SFU, 2x unrolled).
inline void v2d_tree_core_pair(const device bfloat* q, const device bfloat* tab,
                               const device InkV2dTreeSeg& tseg, const constant InkV2dTreeKvTarget& tgt,
                               uint r0, uint has_r1, uint kvh, uint chunk_idx,
                               constant InkV2dTreeAttnArgs& a, uint lane,
                               device float* part_o, device float2* part_ml,
                               const device bfloat* sink, const device bfloat* gate, device bfloat* out,
                               bool direct1) {
  const device bfloat* kc = (const device bfloat*)tgt.kc;
  const device bfloat* vc = (const device bfloat*)tgt.vc;
  const uint ring = tgt.ring;
  const uint lr0 = r0 - tseg.row0;
  const uint pos0 = tseg.base_pos + tseg.depths[lr0];
  const uint chunk0 = a.chunk ? a.chunk : v2d_decode_chunk(pos0, a.chunks, a.chunk_max);
  const uint lo0 = a.window && pos0 + 1u > a.window ? pos0 + 1u - a.window : 0u;
  const uint first0 = a.window ? lo0 / chunk0 : 0u;
  const uint c0 = first0 + chunk_idx;
  const bool v0 = (c0 <= pos0 / chunk0) && !(a.window && c0 < lo0 / chunk0);
  if (has_r1 == 0u) {
    if (!v0) return;
    const uint from0 = max(lo0, c0 * chunk0), to0 = min(pos0 + 1u, (c0 + 1u) * chunk0);
    const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
    float4 q0[3];
    for (uint g = 0u; g < 3u; ++g) q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2D_D + lane * 4u));
    float4 acc0[3];
    float top_l, tot_l;
    v2d_tree_accum_r1(kc, vc, tab, tseg, q0, lr0, pos0, ring, prow0, kvh, from0, to0, a.scale, lane, top_l, tot_l, acc0);
    if (direct1) {
      v2d_direct1_finish(acc0, top_l, tot_l, 0u, sink, gate, out, prow0, lane);
    } else {
      if (lane < 3u) part_ml[(prow0 + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
      for (uint g = 0u; g < 3u; ++g) *(device float4*)(part_o + ((prow0 + g) * a.chunks + chunk_idx) * V2D_D + lane * 4u) = acc0[g];
    }
    return;
  }
  const uint r1 = r0 + 1u;
  const uint lr1 = lr0 + 1u;
  const uint pos1 = tseg.base_pos + tseg.depths[lr1];
  const uint chunk1 = a.chunk ? a.chunk : v2d_decode_chunk(pos1, a.chunks, a.chunk_max);
  const uint lo1 = a.window && pos1 + 1u > a.window ? pos1 + 1u - a.window : 0u;
  const uint first1 = a.window ? lo1 / chunk1 : 0u;
  const uint c1 = first1 + chunk_idx;
  const bool v1 = (c1 <= pos1 / chunk1) && !(a.window && c1 < lo1 / chunk1);
  if (!v0 && !v1) return;
  if (chunk0 != chunk1 || first0 != first1 || !v0 || !v1) {
    if (v0) {
      const uint from0 = max(lo0, c0 * chunk0), to0 = min(pos0 + 1u, (c0 + 1u) * chunk0);
      const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
      float4 q0[3];
      for (uint g = 0u; g < 3u; ++g) q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2D_D + lane * 4u));
      float4 acc0[3];
      float top_l, tot_l;
      v2d_tree_accum_r1(kc, vc, tab, tseg, q0, lr0, pos0, ring, prow0, kvh, from0, to0, a.scale, lane, top_l, tot_l, acc0);
      if (direct1) {
        v2d_direct1_finish(acc0, top_l, tot_l, 0u, sink, gate, out, prow0, lane);
      } else {
        if (lane < 3u) part_ml[(prow0 + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
        for (uint g = 0u; g < 3u; ++g) *(device float4*)(part_o + ((prow0 + g) * a.chunks + chunk_idx) * V2D_D + lane * 4u) = acc0[g];
      }
    }
    if (v1) {
      const uint from1 = max(lo1, c1 * chunk1), to1 = min(pos1 + 1u, (c1 + 1u) * chunk1);
      const size_t prow1 = size_t(r1) * a.heads + size_t(kvh) * 3u;
      float4 q1[3];
      for (uint g = 0u; g < 3u; ++g) q1[g] = float4(*(const device bfloat4*)(q + (prow1 + g) * V2D_D + lane * 4u));
      float4 acc1[3];
      float top_l, tot_l;
      v2d_tree_accum_r1(kc, vc, tab, tseg, q1, lr1, pos1, ring, prow1, kvh, from1, to1, a.scale, lane, top_l, tot_l, acc1);
      if (direct1) {
        v2d_direct1_finish(acc1, top_l, tot_l, 0u, sink, gate, out, prow1, lane);
      } else {
        if (lane < 3u) part_ml[(prow1 + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
        for (uint g = 0u; g < 3u; ++g) *(device float4*)(part_o + ((prow1 + g) * a.chunks + chunk_idx) * V2D_D + lane * 4u) = acc1[g];
      }
    }
    return;
  }
  const uint from0 = max(lo0, c0 * chunk0), to0 = min(pos0 + 1u, (c0 + 1u) * chunk0);
  const uint from1 = max(lo1, c0 * chunk0), to1 = min(pos1 + 1u, (c0 + 1u) * chunk0);
  const uint pfx_to0 = min(to0, tseg.base_pos);
  const uint pfx_to1 = min(to1, tseg.base_pos);
  const size_t prow0 = size_t(r0) * a.heads + size_t(kvh) * 3u;
  const size_t prow1 = size_t(r1) * a.heads + size_t(kvh) * 3u;
  float4 q0[3], q1[3];
  for (uint g = 0u; g < 3u; ++g) {
    q0[g] = float4(*(const device bfloat4*)(q + (prow0 + g) * V2D_D + lane * 4u));
    q1[g] = float4(*(const device bfloat4*)(q + (prow1 + g) * V2D_D + lane * 4u));
  }
  float4 acc0[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float4 acc1[3] = { float4(0.0f), float4(0.0f), float4(0.0f) };
  float top_l = -INFINITY, tot_l = 0.0f;
  if (from0 < pfx_to0 || from1 < pfx_to1) {
    v2d_accum_pair(kc, vc, tab, q0, q1, pos0, pos1, ring, prow0, prow1, kvh,
                   min(from0, pfx_to0), pfx_to0, min(from1, pfx_to1), pfx_to1,
                   a.scale, lane, top_l, tot_l, acc0, acc1);
  }
  const size_t head = size_t(kvh) * ring * V2D_D;
  const uint tree_from0 = max(from0, tseg.base_pos);
  for (uint kp = tree_from0; kp < to0; ++kp) {
    const uint anc = uint(tseg.anc_row[lr0][kp - tseg.base_pos]);
    const uint phys = (tseg.base_pos + anc) % ring;
    const size_t at = head + size_t(phys) * V2D_D + lane * 4u;
    v2d_step1_r0(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q0, tab, prow0, pos0 - kp, a.scale, lane, top_l, tot_l, acc0);
  }
  const uint tree_from1 = max(from1, tseg.base_pos);
  for (uint kp = tree_from1; kp < to1; ++kp) {
    const uint anc = uint(tseg.anc_row[lr1][kp - tseg.base_pos]);
    const uint phys = (tseg.base_pos + anc) % ring;
    const size_t at = head + size_t(phys) * V2D_D + lane * 4u;
    v2d_step1_r1(float4(*(const device bfloat4*)(kc + at)), float4(*(const device bfloat4*)(vc + at)),
                 q1, tab, prow1, pos1 - kp, a.scale, lane, top_l, tot_l, acc1);
  }
  if (direct1) {
    v2d_direct1_finish(acc0, top_l, tot_l, 0u, sink, gate, out, prow0, lane);
    v2d_direct1_finish(acc1, top_l, tot_l, 3u, sink, gate, out, prow1, lane);
  } else {
    if (lane < 3u) part_ml[(prow0 + lane) * a.chunks + chunk_idx] = float2(top_l, tot_l);
    if (lane >= 3u && lane < 6u) part_ml[(prow1 + (lane - 3u)) * a.chunks + chunk_idx] = float2(top_l, tot_l);
    for (uint g = 0u; g < 3u; ++g) {
      *(device float4*)(part_o + ((prow0 + g) * a.chunks + chunk_idx) * V2D_D + lane * 4u) = acc0[g];
      *(device float4*)(part_o + ((prow1 + g) * a.chunks + chunk_idx) * V2D_D + lane * 4u) = acc1[g];
    }
  }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_tree_gqa_v2(
    const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    const device InkV2dTreeSeg* tsegs [[buffer(2)]], const constant InkV2dTreeKvTarget* targets [[buffer(3)]],
    constant InkV2dRowPair* pairs [[buffer(4)]], device float* part_o [[buffer(5)]],
    device float2* part_ml [[buffer(6)]], constant InkV2dTreeAttnArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  const uint pair_idx = tg.x / a.kv_heads, kvh = tg.x % a.kv_heads;
  if (pair_idx >= a.rows) return;
  const InkV2dRowPair rp = pairs[pair_idx];
  v2d_tree_core_pair(q, tab, tsegs[rp.seg_idx], targets[rp.seg_idx], rp.r0, rp.has_r1, kvh, tg.y, a, lane,
                     part_o, part_ml, nullptr, nullptr, nullptr, false);
}

[[max_total_threads_per_threadgroup(32)]]
kernel void tf_ink2_attn_tree_gqa_v2_direct1(
    const device bfloat* q [[buffer(0)]], const device bfloat* tab [[buffer(1)]],
    const device InkV2dTreeSeg* tsegs [[buffer(2)]], const constant InkV2dTreeKvTarget* targets [[buffer(3)]],
    constant InkV2dRowPair* pairs [[buffer(4)]], const device bfloat* sink [[buffer(5)]],
    const device bfloat* gate [[buffer(6)]], device bfloat* out [[buffer(7)]],
    constant InkV2dTreeAttnArgs& a [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]) {
  const uint pair_idx = tg / a.kv_heads, kvh = tg % a.kv_heads;
  if (pair_idx >= a.rows) return;
  const InkV2dRowPair rp = pairs[pair_idx];
  v2d_tree_core_pair(q, tab, tsegs[rp.seg_idx], targets[rp.seg_idx], rp.r0, rp.has_r1, kvh, 0u, a, lane,
                     nullptr, nullptr, sink, gate, out, true);
}
