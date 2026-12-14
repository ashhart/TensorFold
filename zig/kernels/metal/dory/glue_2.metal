// out = bf16(l2(bf16(silu(gs) * us))), gs = bf16(g * su_g), us = bf16(u * su_u); register-direct <= 8192.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_swiglu_l2(
    const device bfloat* g [[buffer(0)]],
    const device bfloat* u [[buffer(1)]],
    const device float* su_g [[buffer(2)]],
    const device float* su_u [[buffer(3)]],
    constant dory_args& a [[buffer(4)]],
    device bfloat* out [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const size_t gbase = (size_t)row * a.stride;
  const size_t ubase = (size_t)row * a.extra;
  const size_t obase = (size_t)row * a.width;
  if (a.width >= 128u && (a.width & 127u) == 0u && a.width <= 8192u) {
    threadgroup float part[32];
    const uint chunks = a.width / 128u;
    const uint n_sgs = min(chunks, 32u);
    const uint c0 = sg;
    const uint c1 = sg + n_sgs;
    const uint b0 = c0 * 128u;
    const uint b1 = c1 * 128u;
    float mv0[4], mv1[4];
    float sum = 0.0f;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b0 + lane + 32u * j;
      const float gs = float(bfloat(float(g[gbase + col]) * su_g[col]));
      const float us = float(bfloat(float(u[ubase + col]) * su_u[col]));
      const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
      mv0[j] = float(bfloat(silu_gs * us));
      sum = fma(mv0[j], mv0[j], sum);
    }
    if (c1 < chunks) {
      DORY_UNROLL_4
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = b1 + lane + 32u * j;
        const float gs = float(bfloat(float(g[gbase + col]) * su_g[col]));
        const float us = float(bfloat(float(u[ubase + col]) * su_u[col]));
        const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
        mv1[j] = float(bfloat(silu_gs * us));
        sum = fma(mv1[j], mv1[j], sum);
      }
    }
    const float inv = dory_inv_l2_sgs(sum, a.eps, sg, lane, n_sgs, part);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b0 + lane + 32u * j;
      out[obase + col] = bfloat(mv0[j] * inv);
    }
    if (c1 < chunks) {
      DORY_UNROLL_4
      for (uint j = 0u; j < 4u; ++j) {
        const uint col = b1 + lane + 32u * j;
        out[obase + col] = bfloat(mv1[j] * inv);
      }
    }
    return;
  }
  threadgroup float part[8];
  float sum = 0.0f;
  for (uint i = tid; i < a.width; i += 256u) {
    const float gs = float(bfloat(float(g[gbase + i]) * su_g[i]));
    const float us = float(bfloat(float(u[ubase + i]) * su_u[i]));
    const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
    const float mv = float(bfloat(silu_gs * us));
    sum = fma(mv, mv, sum);
  }
  const float inv = dory_inv_l2(sum, a.eps, tid, part);
  for (uint i = tid; i < a.width; i += 256u) {
    const float gs = float(bfloat(float(g[gbase + i]) * su_g[i]));
    const float us = float(bfloat(float(u[ubase + i]) * su_u[i]));
    const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
    const float mv = float(bfloat(silu_gs * us));
    out[obase + i] = bfloat(mv * inv);
  }
}

// Fused EXL3 rot_out + swiglu_l2 + rot_in(down.suh): up to 32 SGs, 0 tmp[], 1 barrier, 0-ULP exact.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_rot_swiglu_rot(
    const device float* sums_g [[buffer(0)]],
    const device float* sums_u [[buffer(1)]],
    const device half* svg [[buffer(2)]],
    const device half* svu [[buffer(3)]],
    const device float* su_g [[buffer(4)]],
    const device float* su_u [[buffer(5)]],
    const device half* down_suh [[buffer(6)]],
    constant dory_args& a [[buffer(7)]],
    device half* rot_dst [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part[64];
  const size_t base = (size_t)row * a.width;
  const size_t plane = (size_t)a.rows * a.width;
  const uint split_k = a.extra;
  const float inv_sqrt128 = 0.08838834764831845f;
  const uint chunks = a.width / 128u;
  const uint n_sgs = min(chunks, 32u);
  const uint c0 = sg;
  const uint c1 = sg + n_sgs;
  const uint b0 = c0 * 128u;
  const uint b1 = c1 * 128u;
  float mv0[4], mv1[4];
  {
    float gv[4], uv[4];
    float sum0 = 0.0f;
    dory_sk_load4(gv, sums_g + base + b0 + lane, plane, split_k);
    dory_sk_load4(uv, sums_u + base + b0 + lane, plane, split_k);
    dory_fwht128(gv, lane);
    dory_fwht128(uv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b0 + lane + 32u * j;
      const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
      const float u_bf = float(bfloat((uv[j] * inv_sqrt128) * float(svu[col])));
      const float gs = float(bfloat(g_bf * su_g[col]));
      const float us = float(bfloat(u_bf * su_u[col]));
      const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
      mv0[j] = float(bfloat(silu_gs * us));
      sum0 = fma(mv0[j], mv0[j], sum0);
    }
    const float cs0 = simd_sum(sum0);
    if (lane == 0u) part[c0] = cs0;
  }
  if (c1 < chunks) {
    float gv[4], uv[4];
    float sum1 = 0.0f;
    dory_sk_load4(gv, sums_g + base + b1 + lane, plane, split_k);
    dory_sk_load4(uv, sums_u + base + b1 + lane, plane, split_k);
    dory_fwht128(gv, lane);
    dory_fwht128(uv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b1 + lane + 32u * j;
      const float g_bf = float(bfloat((gv[j] * inv_sqrt128) * float(svg[col])));
      const float u_bf = float(bfloat((uv[j] * inv_sqrt128) * float(svu[col])));
      const float gs = float(bfloat(g_bf * su_g[col]));
      const float us = float(bfloat(u_bf * su_u[col]));
      const float silu_gs = precise::divide(gs, 1.0f + precise::exp(-gs));
      mv1[j] = float(bfloat(silu_gs * us));
      sum1 = fma(mv1[j], mv1[j], sum1);
    }
    const float cs1 = simd_sum(sum1);
    if (lane == 0u) part[c1] = cs1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float part_ss = 0.0f;
  for (uint c = lane; c < chunks; c += 32u) part_ss += part[c];
  const float inv = precise::divide(1.0f, precise::sqrt(simd_sum(part_ss) + a.eps));
  {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b0 + lane + 32u * j;
      rv[j] = float(bfloat(mv0[j] * inv)) * float(down_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + b0 + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  }
  if (c1 < chunks) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = b1 + lane + 32u * j;
      rv[j] = float(bfloat(mv1[j] * inv)) * float(down_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + b1 + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  }
}

// Fused EXL3 split-K reduce + rot_out + slerp_rows + optional rot_in(next_suh).
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_rot_slerp_rot(
    const device bfloat* res [[buffer(0)]],
    const device float* sums_out [[buffer(1)]],
    const device half* sv_out [[buffer(2)]],
    const device bfloat* alpha [[buffer(3)]],
    const device half* next_suh [[buffer(4)]],
    constant dory_args& a [[buffer(5)]],
    device bfloat* h_dst [[buffer(6)]],
    device half* rot_dst [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part_a[32], part_b[32], part_z[32];
  const size_t base = (size_t)row * a.width;
  const size_t plane = (size_t)a.rows * a.width;
  const float inv_sqrt128 = 0.08838834764831845f;
  const uint chunks = a.width / 128u;
  const uint cbase = sg * 128u;
  const uint split_k = a.extra;
  float ov[4];
  if (split_k == 1u) {
    const device float* s0 = sums_out + base + cbase + lane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      ov[j] = s0[32u * j];
    }
  } else if (split_k == 2u) {
    const device float* s0 = sums_out + base + cbase + lane;
    const device float* s1 = s0 + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      ov[j] = s0[off] + s1[off];
    }
  } else if (split_k == 4u) {
    const device float* s0 = sums_out + base + cbase + lane;
    const device float* s1 = s0 + plane;
    const device float* s2 = s1 + plane;
    const device float* s3 = s2 + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      ov[j] = ((s0[off] + s1[off]) + s2[off]) + s3[off];
    }
  } else if (split_k == 8u) {
    const device float* s0 = sums_out + base + cbase + lane;
    const device float* s1 = s0 + plane;
    const device float* s2 = s1 + plane;
    const device float* s3 = s2 + plane;
    const device float* s4 = s3 + plane;
    const device float* s5 = s4 + plane;
    const device float* s6 = s5 + plane;
    const device float* s7 = s6 + plane;
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint off = 32u * j;
      ov[j] = (((s0[off] + s1[off]) + (s2[off] + s3[off])) + ((s4[off] + s5[off]) + (s6[off] + s7[off])));
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const size_t idx = base + cbase + lane + 32u * j;
      float acc = sums_out[idx];
      for (uint sk = 1u; sk < split_k; ++sk) acc += sums_out[sk * plane + idx];
      ov[j] = acc;
    }
  }
  dory_fwht128(ov, lane);
  float xa[4], xb[4];
  float sa = 0.0f, sb = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    xa[j] = float(res[base + col]);
    xb[j] = float(bfloat((ov[j] * inv_sqrt128) * float(sv_out[col])));
    sa = fma(xa[j], xa[j], sa);
    sb = fma(xb[j], xb[j], sb);
  }
  sa = simd_sum(sa);
  sb = simd_sum(sb);
  if (lane == 0u) {
    part_a[sg] = sa;
    part_b[sg] = sb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ta = simd_sum(lane < chunks ? part_a[lane] : 0.0f);
  const float tb = simd_sum(lane < chunks ? part_b[lane] : 0.0f);
  const float ia = precise::divide(1.0f, precise::sqrt(ta + a.eps));
  const float ib = precise::divide(1.0f, precise::sqrt(tb + a.eps));
  float zv[4];
  float sz = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float na = float(bfloat(xa[j] * ia));
    const float nb = float(bfloat(xb[j] * ib));
    const float lr = fabs(float(alpha[col]) * a.scale);
    zv[j] = na + lr * (nb - na);
    sz = fma(zv[j], zv[j], sz);
  }
  const float iz = dory_inv_l2_sgs(sz, a.eps, sg, lane, chunks, part_z);
  if (a.stride != 0u) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat hv = bfloat(zv[j] * iz);
      h_dst[base + col] = hv;
      rv[j] = float(hv) * float(next_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      h_dst[base + col] = bfloat(zv[j] * iz);
    }
  }
}

// a.extra = split_k; a.stride = has_next_rot | (n_taps << 1) | (tap_idx << 8).
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_exl3_rot_slerp_rot_tap(
    const device bfloat* res [[buffer(0)]],
    const device float* sums_out [[buffer(1)]],
    const device half* sv_out [[buffer(2)]],
    const device bfloat* alpha [[buffer(3)]],
    const device half* next_suh [[buffer(4)]],
    constant dory_args& a [[buffer(5)]],
    device bfloat* h_dst [[buffer(6)]],
    device half* rot_dst [[buffer(7)]],
    device bfloat* tap_dst [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  threadgroup float part_a[32], part_b[32], part_z[32];
  const size_t base = (size_t)row * a.width;
  const size_t plane = (size_t)a.rows * a.width;
  const float inv_sqrt128 = 0.08838834764831845f;
  const uint chunks = a.width / 128u;
  const uint cbase = sg * 128u;
  float ov[4];
  dory_sk_load4(ov, sums_out + base + cbase + lane, plane, a.extra);
  dory_fwht128(ov, lane);
  float xa[4], xb[4];
  float sa = 0.0f, sb = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    xa[j] = float(res[base + col]);
    xb[j] = float(bfloat((ov[j] * inv_sqrt128) * float(sv_out[col])));
    sa = fma(xa[j], xa[j], sa);
    sb = fma(xb[j], xb[j], sb);
  }
  sa = simd_sum(sa);
  sb = simd_sum(sb);
  if (lane == 0u) {
    part_a[sg] = sa;
    part_b[sg] = sb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ta = simd_sum(lane < chunks ? part_a[lane] : 0.0f);
  const float tb = simd_sum(lane < chunks ? part_b[lane] : 0.0f);
  const float ia = precise::divide(1.0f, precise::sqrt(ta + a.eps));
  const float ib = precise::divide(1.0f, precise::sqrt(tb + a.eps));
  float zv[4];
  float sz = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const float na = float(bfloat(xa[j] * ia));
    const float nb = float(bfloat(xb[j] * ib));
    const float lr = fabs(float(alpha[col]) * a.scale);
    zv[j] = na + lr * (nb - na);
    sz = fma(zv[j], zv[j], sz);
  }
  const float iz = dory_inv_l2_sgs(sz, a.eps, sg, lane, chunks, part_z);
  const bool do_rot = (a.stride & 1u) != 0u;
  const uint n_taps = (a.stride >> 1u) & 0x7Fu;
  const uint tap_idx = a.stride >> 8u;
  const size_t tbase = ((size_t)row * n_taps + tap_idx) * a.width;
  if (do_rot) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat hv = bfloat(zv[j] * iz);
      h_dst[base + col] = hv;
      if (n_taps != 0u) tap_dst[tbase + col] = hv;
      rv[j] = float(hv) * float(next_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat hv = bfloat(zv[j] * iz);
      h_dst[base + col] = hv;
      if (n_taps != 0u) tap_dst[tbase + col] = hv;
    }
  }
}

// Fused loop-0 enter: copy h to input and state, normalize sum to h, optional next rot_in.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_enter0_l2_rot(
    device bfloat* h [[buffer(0)]],
    device bfloat* input_dst [[buffer(1)]],
    device bfloat* state_dst [[buffer(2)]],
    const device half* next_suh [[buffer(3)]],
    constant dory_args& a [[buffer(4)]],
    device half* rot_dst [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint chunks = a.width / 128u;
  if (sg >= chunks) return;
  threadgroup float part[32];
  const size_t base = (size_t)row * a.width;
  const uint cbase = sg * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float xv[4];
  float ss = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const bfloat hb = h[base + col];
    input_dst[base + col] = hb;
    state_dst[base + col] = hb;
    const float f = float(hb);
    const float sum2 = float(bfloat(f + f));
    xv[j] = sum2;
    ss = fma(sum2, sum2, ss);
  }
  const float inv = dory_inv_l2_sgs(ss, a.eps, sg, lane, chunks, part);
  if (a.stride != 0u) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat hv = bfloat(xv[j] * inv);
      h[base + col] = hv;
      rv[j] = float(hv) * float(next_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      h[base + col] = bfloat(xv[j] * inv);
    }
  }
}

// Fused loop-to-loop boundary: L2(h) to state (and optional tap), L2(state + input) to h and optional rot_in.
[[max_total_threads_per_threadgroup(1024)]] [[kernel]] void tf_dory_leave_enter_rot(
    device bfloat* h [[buffer(0)]],
    const device bfloat* input_src [[buffer(1)]],
    device bfloat* state_dst [[buffer(2)]],
    const device half* next_suh [[buffer(3)]],
    constant dory_args& a [[buffer(4)]],
    device half* rot_dst [[buffer(5)]],
    device bfloat* tap_dst [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  if (row >= a.rows) return;
  const uint chunks = a.width / 128u;
  if (sg >= chunks) return;
  threadgroup float part1[32], part2[32];
  const size_t base = (size_t)row * a.width;
  const uint cbase = sg * 128u;
  const float inv_sqrt128 = 0.08838834764831845f;
  float xh[4];
  float s1 = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    xh[j] = float(h[base + col]);
    s1 = fma(xh[j], xh[j], s1);
  }
  const float inv1 = dory_inv_l2_sgs(s1, a.eps, sg, lane, chunks, part1);
  const uint n_taps = a.extra >> 8u;
  const uint tap_idx = a.extra & 0xFFu;
  const size_t tbase = ((size_t)row * n_taps + tap_idx) * a.width;
  float xv[4];
  float s2 = 0.0f;
  DORY_UNROLL_4
  for (uint j = 0u; j < 4u; ++j) {
    const uint col = cbase + lane + 32u * j;
    const bfloat st_bf = bfloat(xh[j] * inv1);
    state_dst[base + col] = st_bf;
    if (n_taps != 0u) tap_dst[tbase + col] = st_bf;
    xv[j] = float(bfloat(float(st_bf) + float(input_src[base + col])));
    s2 = fma(xv[j], xv[j], s2);
  }
  const float inv2 = dory_inv_l2_sgs(s2, a.eps, sg, lane, chunks, part2);
  if (a.stride != 0u) {
    float rv[4];
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      const bfloat hv = bfloat(xv[j] * inv2);
      h[base + col] = hv;
      rv[j] = float(hv) * float(next_suh[col]);
    }
    dory_fwht128(rv, lane);
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      rot_dst[base + cbase + lane + 32u * j] = half(rv[j] * inv_sqrt128);
    }
  } else {
    DORY_UNROLL_4
    for (uint j = 0u; j < 4u; ++j) {
      const uint col = cbase + lane + 32u * j;
      h[base + col] = bfloat(xv[j] * inv2);
    }
  }
}
