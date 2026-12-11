inline void dory_exl3_rot_qk_rope_l2_body(
    const device float* SQ,
    const device float* SK,
    const device float* SV,
    const device half* svq,
    const device half* svk,
    const device half* svv,
    const device float* rope_cs,
    const device float* qs,
    device bfloat* QN,
    device bfloat* KC,
    device bfloat* VC,
    uint heads,
    uint kv_heads,
    uint q_stride,
    uint kv_stride,
    uint pos,
    uint ring,
    float eps,
    uint row_off,
    uint split_k,
    size_t prows,
    uint unit,
    uint row,
    uint q_out_row,
    uint lane) {
  const uint sum_row = row_off + row;
  const float inv_sqrt128 = 0.08838834764831845f;
  if (unit >= heads + kv_heads) {
    const uint head = unit - (heads + kv_heads);
    const size_t slot = ring ? ((size_t)(pos + row) % ring) : (size_t)(pos + row);
    const size_t kvw = (size_t)kv_heads * 256u;
    device bfloat* vc = VC + slot * kvw + (size_t)head * 256u;
    const device float* vsrc = SV + (size_t)sum_row * kv_stride + (size_t)head * 256u;
    const size_t vplane = prows * kv_stride;
    const device half* svvh = svv + (size_t)head * 256u;
    float v0[4], v1[4];
    dory_sk_load4(v0, vsrc + lane, vplane, split_k);
    dory_sk_load4(v1, vsrc + lane + 128u, vplane, split_k);
    dory_fwht128(v0, lane);
    dory_fwht128(v1, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint d = lane + 32u * j;
      vc[d] = bfloat((v0[j] * inv_sqrt128) * float(svvh[d]));
      vc[d + 128u] = bfloat((v1[j] * inv_sqrt128) * float(svvh[d + 128u]));
    }
    return;
  }
  const bool is_q = unit < heads;
  const uint head = is_q ? unit : unit - heads;
  const device float* ssrc = is_q ? (SQ + (size_t)sum_row * q_stride + (size_t)head * 256u)
                                  : (SK + (size_t)sum_row * kv_stride + (size_t)head * 256u);
  const size_t splane = prows * (is_q ? q_stride : kv_stride);
  const device half* svs = is_q ? (svq + (size_t)head * 256u) : (svk + (size_t)head * 256u);
  float x0[4], x1[4];
  dory_sk_load4(x0, ssrc + lane, splane, split_k);
  dory_sk_load4(x1, ssrc + lane + 128u, splane, split_k);
  dory_fwht128(x0, lane);
  dory_fwht128(x1, lane);
  const device float* cs = rope_cs + (size_t)sum_row * 256u;
  float y0[4], y1[4];
  float ss = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const float bx0 = float(bfloat((x0[j] * inv_sqrt128) * float(svs[d])));
    const float bx1 = float(bfloat((x1[j] * inv_sqrt128) * float(svs[d + 128u])));
    const float c = cs[d];
    const float sn = cs[128u + d];
    const float r0 = float(bfloat(bx0 * c - bx1 * sn));
    const float r1 = float(bfloat(bx1 * c + bx0 * sn));
    y0[j] = r0;
    y1[j] = r1;
    ss = fma(r0, r0, ss);
    ss = fma(r1, r1, ss);
  }
  const float inv_n = precise::divide(1.0f, precise::sqrt(simd_sum(ss) + eps));
  if (is_q) {
    device bfloat* dst = QN + ((size_t)q_out_row * heads + head) * 256u;
    const device float* qsh = qs + (size_t)head * 256u;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint d = lane + 32u * j;
      dst[d] = bfloat(qsh[d] * float(bfloat(y0[j] * inv_n)));
      dst[d + 128u] = bfloat(qsh[d + 128u] * float(bfloat(y1[j] * inv_n)));
    }
    return;
  }
  const size_t slot = ring ? ((size_t)(pos + row) % ring) : (size_t)(pos + row);
  const size_t kvw = (size_t)kv_heads * 256u;
  device bfloat* kc = KC + slot * kvw + (size_t)head * 256u;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    kc[d] = bfloat(y0[j] * inv_n);
    kc[d + 128u] = bfloat(y1[j] * inv_n);
  }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_qk_rope_l2_batch(
    const device float* SQ [[buffer(0)]],
    const device float* SK [[buffer(1)]],
    const device float* SV [[buffer(2)]],
    const device half* svq [[buffer(3)]],
    const device half* svk [[buffer(4)]],
    const device half* svv [[buffer(5)]],
    const device float* rope_cs [[buffer(6)]],
    const device float* qs [[buffer(7)]],
    constant dory_qk_batch_args& a [[buffer(8)]],
    constant dory_seg_desc* segs [[buffer(9)]],
    device bfloat* QN [[buffer(10)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, seg_idx = tg.z;
  if (unit >= a.heads + 2u * a.kv_heads || seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows) return;
  const size_t prows = (a.plane_rows != 0u) ? (size_t)a.plane_rows : (size_t)desc.rows;
  dory_exl3_rot_qk_rope_l2_body(
      SQ, SK, SV, svq, svk, svv, rope_cs, qs,
      QN, (device bfloat*)desc.k_ptr, (device bfloat*)desc.v_ptr,
      a.heads, a.kv_heads, a.q_stride, a.kv_stride,
      desc.p0, desc.ring, a.eps, desc.row_off, a.split_k, prows, unit, row, desc.row_off + row, lane);
}

inline void dory_exl3_rot_g_sig_chunk(
    device float* SG,
    const device half* svg,
    const device float* sg_scale,
    uint q_stride,
    uint sum_row,
    uint chunk,
    uint split_k,
    size_t plane,
    uint lane) {
  const uint cbase = chunk * 128u;
  const size_t base = (size_t)sum_row * q_stride + cbase;
  const float inv_sqrt128 = 0.08838834764831845f;
  float gv[4];
  dory_sk_load4(gv, SG + base + lane, plane, split_k);
  dory_fwht128(gv, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
    const float g_sc = g_bf * sg_scale[col];
    SG[(size_t)sum_row * q_stride + col] = precise::divide(1.0f, 1.0f + precise::exp(-g_sc));
  }
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_qkvg_rope_l2_batch(
    const device float* SQ [[buffer(0)]],
    const device float* SK [[buffer(1)]],
    const device float* SV [[buffer(2)]],
    device float* SG [[buffer(3)]],
    const device half* svq [[buffer(4)]],
    const device half* svk [[buffer(5)]],
    const device half* svv [[buffer(6)]],
    const device half* svg [[buffer(7)]],
    const device float* sg_scale [[buffer(8)]],
    const device float* rope_cs [[buffer(9)]],
    const device float* qs [[buffer(10)]],
    constant dory_qk_batch_args& a [[buffer(11)]],
    constant dory_seg_desc* segs [[buffer(12)]],
    device bfloat* QN [[buffer(13)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y, seg_idx = tg.z;
  const uint qkv_units = a.heads + 2u * a.kv_heads;
  const uint g_chunks = a.q_stride / 128u;
  if (unit >= qkv_units + g_chunks || seg_idx >= a.n_segs) return;
  const dory_seg_desc desc = segs[seg_idx];
  if (row >= desc.rows) return;
  const size_t prows = (a.plane_rows != 0u) ? (size_t)a.plane_rows : (size_t)desc.rows;
  if (unit >= qkv_units) {
    dory_exl3_rot_g_sig_chunk(SG, svg, sg_scale, a.q_stride, desc.row_off + row, unit - qkv_units, a.split_k, prows * a.q_stride, lane);
    return;
  }
  dory_exl3_rot_qk_rope_l2_body(
      SQ, SK, SV, svq, svk, svv, rope_cs, qs,
      QN, (device bfloat*)desc.k_ptr, (device bfloat*)desc.v_ptr,
      a.heads, a.kv_heads, a.q_stride, a.kv_stride,
      desc.p0, desc.ring, a.eps, desc.row_off, a.split_k, prows, unit, row, desc.row_off + row, lane);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_qkvg_rope_l2(
    const device float* SQ [[buffer(0)]],
    const device float* SK [[buffer(1)]],
    const device float* SV [[buffer(2)]],
    device float* SG [[buffer(3)]],
    const device half* svq [[buffer(4)]],
    const device half* svk [[buffer(5)]],
    const device half* svv [[buffer(6)]],
    const device half* svg [[buffer(7)]],
    const device float* sg_scale [[buffer(8)]],
    const device float* rope_cs [[buffer(9)]],
    const device float* qs [[buffer(10)]],
    constant dory_qk_args& a [[buffer(11)]],
    device bfloat* QN [[buffer(12)]],
    device bfloat* KC [[buffer(13)]],
    device bfloat* VC [[buffer(14)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  const uint qkv_units = a.heads + 2u * a.kv_heads;
  const uint g_chunks = a.q_stride / 128u;
  if (unit >= qkv_units + g_chunks || row >= a.rows) return;
  const size_t prows = (a.plane_rows != 0u) ? (size_t)a.plane_rows : (size_t)a.rows;
  if (unit >= qkv_units) {
    dory_exl3_rot_g_sig_chunk(SG, svg, sg_scale, a.q_stride, a.row_off + row, unit - qkv_units, a.split_k, prows * a.q_stride, lane);
    return;
  }
  dory_exl3_rot_qk_rope_l2_body(
      SQ, SK, SV, svq, svk, svv, rope_cs, qs,
      QN, KC, VC,
      a.heads, a.kv_heads, a.q_stride, a.kv_stride,
      a.pos, a.ring, a.eps, a.row_off, a.split_k, prows, unit, row, row, lane);
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_qk_rope_l2(
    const device float* SQ [[buffer(0)]],
    const device float* SK [[buffer(1)]],
    const device float* SV [[buffer(2)]],
    const device half* svq [[buffer(3)]],
    const device half* svk [[buffer(4)]],
    const device half* svv [[buffer(5)]],
    const device float* rope_cs [[buffer(6)]],
    const device float* qs [[buffer(7)]],
    constant dory_qk_args& a [[buffer(8)]],
    device bfloat* QN [[buffer(9)]],
    device bfloat* KC [[buffer(10)]],
    device bfloat* VC [[buffer(11)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint unit = tg.x, row = tg.y;
  if (unit >= a.heads + 2u * a.kv_heads || row >= a.rows) return;
  const uint sum_row = a.row_off + row;
  const uint split_k = a.split_k;
  const size_t prows = (a.plane_rows != 0u) ? (size_t)a.plane_rows : (size_t)a.rows;
  const float inv_sqrt128 = 0.08838834764831845f;
  if (unit >= a.heads + a.kv_heads) {
    const uint head = unit - (a.heads + a.kv_heads);
    const size_t slot = a.ring ? ((size_t)(a.pos + row) % a.ring) : (size_t)(a.pos + row);
    const size_t kvw = (size_t)a.kv_heads * 256u;
    device bfloat* vc = VC + slot * kvw + (size_t)head * 256u;
    const device float* vsrc = SV + (size_t)sum_row * a.kv_stride + (size_t)head * 256u;
    const size_t vplane = prows * a.kv_stride;
    const device half* svvh = svv + (size_t)head * 256u;
    float v0[4], v1[4];
    dory_sk_load4(v0, vsrc + lane, vplane, split_k);
    dory_sk_load4(v1, vsrc + lane + 128u, vplane, split_k);
    dory_fwht128(v0, lane);
    dory_fwht128(v1, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint d = lane + 32u * j;
      vc[d] = bfloat((v0[j] * inv_sqrt128) * float(svvh[d]));
      vc[d + 128u] = bfloat((v1[j] * inv_sqrt128) * float(svvh[d + 128u]));
    }
    return;
  }
  const bool is_q = unit < a.heads;
  const uint head = is_q ? unit : unit - a.heads;
  const device float* ssrc = is_q ? (SQ + (size_t)sum_row * a.q_stride + (size_t)head * 256u)
                                  : (SK + (size_t)sum_row * a.kv_stride + (size_t)head * 256u);
  const size_t splane = prows * (is_q ? a.q_stride : a.kv_stride);
  const device half* svs = is_q ? (svq + (size_t)head * 256u) : (svk + (size_t)head * 256u);
  float x0[4], x1[4];
  dory_sk_load4(x0, ssrc + lane, splane, split_k);
  dory_sk_load4(x1, ssrc + lane + 128u, splane, split_k);
  dory_fwht128(x0, lane);
  dory_fwht128(x1, lane);
  const device float* cs = rope_cs + (size_t)sum_row * 256u;
  float y0[4], y1[4];
  float ss = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    const float bx0 = float(bfloat((x0[j] * inv_sqrt128) * float(svs[d])));
    const float bx1 = float(bfloat((x1[j] * inv_sqrt128) * float(svs[d + 128u])));
    const float c = cs[d];
    const float sn = cs[128u + d];
    const float r0 = float(bfloat(bx0 * c - bx1 * sn));
    const float r1 = float(bfloat(bx1 * c + bx0 * sn));
    y0[j] = r0;
    y1[j] = r1;
    ss = fma(r0, r0, ss);
    ss = fma(r1, r1, ss);
  }
  const float inv_n = precise::divide(1.0f, precise::sqrt(simd_sum(ss) + a.eps));
  if (is_q) {
    device bfloat* dst = QN + ((size_t)row * a.heads + head) * 256u;
    const device float* qsh = qs + (size_t)head * 256u;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint d = lane + 32u * j;
      dst[d] = bfloat(qsh[d] * float(bfloat(y0[j] * inv_n)));
      dst[d + 128u] = bfloat(qsh[d + 128u] * float(bfloat(y1[j] * inv_n)));
    }
    return;
  }
  const size_t slot = a.ring ? ((size_t)(a.pos + row) % a.ring) : (size_t)(a.pos + row);
  const size_t kvw = (size_t)a.kv_heads * 256u;
  device bfloat* kc = KC + slot * kvw + (size_t)head * 256u;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint d = lane + 32u * j;
    kc[d] = bfloat(y0[j] * inv_n);
    kc[d + 128u] = bfloat(y1[j] * inv_n);
  }
}

// out = bf16(l2(bf16(o * sigmoid(g * sg)))) over the full attention row; register-direct for width % 128 == 0 <=...
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_gate_l2(
    const device bfloat* o [[buffer(0)]],
    const device bfloat* g [[buffer(1)]],
    const device float* sg_scale [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device bfloat* out [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const size_t obase = (size_t)row * a.width;
  const size_t gbase = (size_t)row * a.stride;
  if (a.width >= 256u && (a.width & 255u) == 0u && a.width <= 4096u) {
    threadgroup float part[32];
    const uint heads = a.width / 256u;
    float tv[8];
    if (sg < heads) {
      const uint hbase = sg * 256u + 8u * lane;
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) {
        const uint col = hbase + j;
        const float gv = float(g[gbase + col]) * sg_scale[col];
        const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gv));
        tv[j] = float(bfloat(float(o[obase + col]) * sig));
      }
      ss = fma(tv[0], tv[0], fma(tv[1], tv[1], fma(tv[2], tv[2], fma(tv[3], tv[3],
           fma(tv[4], tv[4], fma(tv[5], tv[5], fma(tv[6], tv[6], tv[7] * tv[7])))))));
      const float hss = simd_sum(ss);
      if (lane == 0u) part[sg] = hss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < heads) {
      const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(lane < heads ? part[lane] : 0.0f) + a.eps));
      const uint hbase = sg * 256u + 8u * lane;
      for (uint j = 0u; j < 8u; ++j) out[obase + hbase + j] = bfloat(tv[j] * inv);
    }
    return;
  }
  if (a.width >= 128u && (a.width & 127u) == 0u && a.width <= 4096u) {
    threadgroup float part[32];
    const uint chunks = a.width / 128u;
    const uint cbase = sg * 128u;
    float tv[4];
    float sum = 0.0f;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const float gv = float(g[gbase + col]) * sg_scale[col];
      const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gv));
      tv[j] = float(bfloat(float(o[obase + col]) * sig));
      sum = fma(tv[j], tv[j], sum);
    }
    const float inv = dory_inv_l2_sgs(sum, a.eps, sg, lane, chunks, part);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      out[obase + col] = bfloat(tv[j] * inv);
    }
    return;
  }
  threadgroup float part[8];
  float sum = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    const float gv = float(g[gbase + i]) * sg_scale[i];
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gv));
    const float tv = float(bfloat(float(o[obase + i]) * sig));
    sum = fma(tv, tv, sum);
  }
  const float inv = dory_inv_l2(sum, a.eps, tid, part);
  for (uint i = tid; i < a.width; i += 256u) {
    const float gv = float(g[gbase + i]) * sg_scale[i];
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-gv));
    const float tv = float(bfloat(float(o[obase + i]) * sig));
    out[obase + i] = bfloat(tv * inv);
  }
}

// Fused EXL3 rot_out + gate_l2 + rot_in(o.suh): 1 SG per 128-col chunk, 0 tmp[], 1 barrier, 0-ULP exact.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_rot_gate_rot(
    const device bfloat* att [[buffer(0)]],
    const device float* sums_g [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device float* sg_scale [[buffer(3)]],
    const device half* o_suh [[buffer(4)]],
    constant dory_args& a [[buffer(5)]],
    device half* rot_dst [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[32];
  const size_t base = (size_t)row * a.width;
  const size_t plane = (size_t)a.rows * a.width;
  const uint split_k = a.extra;
  const float inv_sqrt128 = 0.08838834764831845f;
  const uint chunks = a.width / 128u;
  const uint cbase = sg * 128u;
  float gv[4];
  dory_sk_load4(gv, sums_g + base + cbase + lane, plane, split_k);
  dory_fwht128(gv, lane);
  float tv[4];
  float sum = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
    const float g_sc = g_bf * sg_scale[col];
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-g_sc));
    tv[j] = float(bfloat(float(att[base + col]) * sig));
    sum = fma(tv[j], tv[j], sum);
  }
  const float inv = dory_inv_l2_sgs(sum, a.eps, sg, lane, chunks, part);
  float rv[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    rv[j] = float(bfloat(tv[j] * inv)) * float(o_suh[col]);
  }
  dory_fwht128(rv, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
  }
}

// 2-pass chunk-widened EXL3 rot_out + gate_l2 + rot_in(o.suh): 32 threads/TG, 0 B TG mem, 0-ULP exact to rot_gat...
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_gate_p1(
    const device bfloat* att [[buffer(0)]],
    const device float* sums_g [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device float* sg_scale [[buffer(3)]],
    constant dory_args& a [[buffer(4)]],
    device bfloat* tmp_dst [[buffer(5)]],
    device float* chunk_ss [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  const uint chunks = a.width / 128u;
  if (row >= a.rows || chunk >= chunks) return;
  const size_t base = (size_t)row * a.width;
  const uint cbase = chunk * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float gv[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) gv[j] = sums_g[base + cbase + lane + 32u * j];
  dory_fwht128(gv, lane);
  float sum = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
    const float g_sc = g_bf * sg_scale[col];
    const float sig = precise::divide(1.0f, 1.0f + precise::exp(-g_sc));
    const float tv = float(bfloat(float(att[base + col]) * sig));
    tmp_dst[base + col] = bfloat(tv);
    sum = fma(tv, tv, sum);
  }
  sum = simd_sum(sum);
  if (lane == 0u) chunk_ss[(size_t)row * chunks + chunk] = sum;
}

[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_gate_p2(
    const device float* chunk_ss [[buffer(0)]],
    const device half* o_suh [[buffer(1)]],
    constant dory_args& a [[buffer(2)]],
    device half* rot_dst [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  const uint chunks = a.width / 128u;
  if (row >= a.rows || chunk >= chunks) return;
  const device float* row_ss = chunk_ss + (size_t)row * chunks;
  float part_ss = 0.0f;
  for (uint c = lane; c < chunks; c += 32u) part_ss += row_ss[c];
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(part_ss) + a.eps));
  const size_t base = (size_t)row * a.width;
  const uint cbase = chunk * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  const device bfloat* tmp_src = (const device bfloat*)rot_dst;
  float rv[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    rv[j] = float(bfloat(float(tmp_src[base + col]) * inv)) * float(o_suh[col]);
  }
  dory_fwht128(rv, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
  }
}

// Single-pass L2 + rot_in(o.suh) over pre-gated attention output and per-head sum-of-squares: 32 thr/TG, 0 B TG.
[[max_total_threads_per_threadgroup(32)]] [[kernel]] void tf_dory_exl3_rot_gate_l2_rot(
    const device float* head_ss [[buffer(0)]],
    const device bfloat* gated_att [[buffer(1)]],
    const device half* o_suh [[buffer(2)]],
    constant dory_args& a [[buffer(3)]],
    device half* rot_dst [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint chunk = tg.x, row = tg.y;
  const uint chunks = a.width / 128u;
  if (row >= a.rows || chunk >= chunks) return;
  const device float* row_ss = head_ss + (size_t)row * a.extra;
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(lane < a.extra ? row_ss[lane] : 0.0f) + a.eps));
  const size_t base = (size_t)row * a.width;
  const uint cbase = chunk * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float rv[4];
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    rv[j] = float(bfloat(float(gated_att[base + col]) * inv)) * float(o_suh[col]);
  }
  dory_fwht128(rv, lane);
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
  }
}
