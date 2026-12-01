// Prefill loop controller kernels preserving exact binary32 reduction orders under fp contract(off).

static inline float inkling2_loop_blend_step4(float fdot, float gdot, float hv, float mv) {
  const float f = precise::tanh(fdot);
  const float g = precise::tanh(gdot);
  // Four separately rounded binary32 steps; do not fold these into one expression.
  const float keep = 1.0f - f;
  const float left = keep * hv;
  const float right = g * mv;
  return left + right;
}

// 4-row split-phase fused gates + zeta in 1024 threads (32 SGs, 2 ranks/SG) with 18 KiB BCF staging.
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_inkling2_loop_gates_zeta_r4(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* down0 [[buffer(6)]], const device bfloat* down1 [[buffer(7)]],
    const device bfloat* down2 [[buffer(8)]], device bfloat* zeta [[buffer(9)]],
    constant InkLoopArgs& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 tg_b4[4u * 9u * 2u * 32u];
  threadgroup float red[32], inv_tg[4];
  const uint row0 = tg.x * 4u, role = tg.z;
  if (row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(4u, a.rows - row0);
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  device bfloat* zb = zeta + size_t(role) * a.scratch_stride;

  const uint grp = sg >> 3, t256 = t & 255u, sg8 = sg & 7u;
  const uint w_lane = t256 >> 3, w_half = (t256 >> 2) & 1u, w_sub = t256 & 3u;
  const uint r0 = sg * 2u;
  const device bfloat* wa = down + size_t(r0) * (2u * INKLING_LOOP_H);
  const device bfloat* wb = wa + (2u * INKLING_LOOP_H);
  float4 acc0 = 0.0f, acc1 = 0.0f;

  for (uint phase = 0u; phase < 2u; ++phase) {
    const device float* src = (phase == 0u) ? h : m;
    const uint stride = (phase == 0u) ? INKLING_LOOP_H : a.stride;
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f, x8 = 0.0f;
    if (grp < nr) {
      const device float* sr = src + size_t(row0 + grp) * stride + t256;
      x0 = sr[0u];    x1 = sr[256u];  x2 = sr[512u];
      x3 = sr[768u];  x4 = sr[1024u]; x5 = sr[1280u];
      x6 = sr[1536u]; x7 = sr[1792u]; x8 = sr[2048u];
      float ss = 0.0f;
      ss += x0 * x0; ss += x1 * x1; ss += x2 * x2;
      ss += x3 * x3; ss += x4 * x4; ss += x5 * x5;
      ss += x6 * x6; ss += x7 * x7; ss += x8 * x8;
      const float rs = simd_sum(ss);
      if (lane == 0u) red[grp * 8u + sg8] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t256 == 0u && grp < nr) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[grp * 8u + j];
      inv_tg[grp] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_LOOP_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (grp < nr) {
      const float iv = inv_tg[grp];
      threadgroup bfloat* base = (threadgroup bfloat*)(tg_b4 + (grp * 9u * 2u + w_half) * 32u + w_lane) + w_sub;
      base[0u * 256u] = bfloat(x0 * iv); base[1u * 256u] = bfloat(x1 * iv); base[2u * 256u] = bfloat(x2 * iv);
      base[3u * 256u] = bfloat(x3 * iv); base[4u * 256u] = bfloat(x4 * iv); base[5u * 256u] = bfloat(x5 * iv);
      base[6u * 256u] = bfloat(x6 * iv); base[7u * 256u] = bfloat(x7 * iv); base[8u * 256u] = bfloat(x8 * iv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device bfloat* wap = wa + phase * INKLING_LOOP_H + 8u * lane;
    const device bfloat* wbp = wb + phase * INKLING_LOOP_H + 8u * lane;
    if (nr == 4u) {
      for (uint k = 0u; k < 9u; ++k) {
        const uint off = k * 256u;
        const float4 wa0 = float4(*(const device bfloat4*)(wap + off));
        const float4 wa1 = float4(*(const device bfloat4*)(wap + off + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(wbp + off));
        const float4 wb1 = float4(*(const device bfloat4*)(wbp + off + 4u));
        const uint i0 = (0u * 9u + k) * 64u + lane;
        const float4 v0a = float4(tg_b4[i0]), v0b = float4(tg_b4[i0 + 32u]);
        acc0.x += dot(wa0, v0a) + dot(wa1, v0b); acc1.x += dot(wb0, v0a) + dot(wb1, v0b);
        const uint i1 = (1u * 9u + k) * 64u + lane;
        const float4 v1a = float4(tg_b4[i1]), v1b = float4(tg_b4[i1 + 32u]);
        acc0.y += dot(wa0, v1a) + dot(wa1, v1b); acc1.y += dot(wb0, v1a) + dot(wb1, v1b);
        const uint i2 = (2u * 9u + k) * 64u + lane;
        const float4 v2a = float4(tg_b4[i2]), v2b = float4(tg_b4[i2 + 32u]);
        acc0.z += dot(wa0, v2a) + dot(wa1, v2b); acc1.z += dot(wb0, v2a) + dot(wb1, v2b);
        const uint i3 = (3u * 9u + k) * 64u + lane;
        const float4 v3a = float4(tg_b4[i3]), v3b = float4(tg_b4[i3 + 32u]);
        acc0.w += dot(wa0, v3a) + dot(wa1, v3b); acc1.w += dot(wb0, v3a) + dot(wb1, v3b);
      }
    } else {
      for (uint k = 0u; k < 9u; ++k) {
        const uint off = k * 256u;
        const float4 wa0 = float4(*(const device bfloat4*)(wap + off));
        const float4 wa1 = float4(*(const device bfloat4*)(wap + off + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(wbp + off));
        const float4 wb1 = float4(*(const device bfloat4*)(wbp + off + 4u));
        for (uint r = 0u; r < nr; ++r) {
          const uint idx = (r * 9u + k) * 64u + lane;
          const float4 va = float4(tg_b4[idx]), vb = float4(tg_b4[idx + 32u]);
          acc0[r] += dot(wa0, va) + dot(wa1, vb); acc1[r] += dot(wb0, va) + dot(wb1, vb);
        }
      }
    }
    if (phase == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint r = 0u; r < nr; ++r) {
    device bfloat* dst = zb + size_t(row0 + r) * INKLING_LOOP_RANK + r0;
    const float s0 = simd_sum(acc0[r]), s1 = simd_sum(acc1[r]);
    if (lane == 0u) { dst[0] = bfloat(s0); dst[1] = bfloat(s1); }
  }
}

// Shared-h 3-role fused gates + zeta: normalizes h0 once across Q/K/V, then streams m0..m2.
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_inkling2_loop_gates_zeta_r4_sh3(
    const device float* h0 [[buffer(0)]], const device float* m0 [[buffer(1)]],
    const device float* m1 [[buffer(2)]], const device float* m2 [[buffer(3)]],
    const device bfloat* down0 [[buffer(4)]], const device bfloat* down1 [[buffer(5)]],
    const device bfloat* down2 [[buffer(6)]], device bfloat* zeta [[buffer(7)]],
    constant InkLoopArgs& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_buf[4u * INKLING_LOOP_H];
  threadgroup float red[32], inv_tg[4];
  const uint row0 = tg.x * 4u;
  if (row0 >= a.rows) return;
  const uint nr = min(4u, a.rows - row0);
  const uint grp = sg >> 3, t256 = t & 255u, sg8 = sg & 7u;
  const uint r0 = sg * 2u;

  {
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f, x8 = 0.0f;
    if (grp < nr) {
      const device float* hr = h0 + size_t(row0 + grp) * INKLING_LOOP_H + t256;
      x0 = hr[0u];    x1 = hr[256u];  x2 = hr[512u];
      x3 = hr[768u];  x4 = hr[1024u]; x5 = hr[1280u];
      x6 = hr[1536u]; x7 = hr[1792u]; x8 = hr[2048u];
      float ss = 0.0f;
      ss += x0 * x0; ss += x1 * x1; ss += x2 * x2;
      ss += x3 * x3; ss += x4 * x4; ss += x5 * x5;
      ss += x6 * x6; ss += x7 * x7; ss += x8 * x8;
      const float rs = simd_sum(ss);
      if (lane == 0u) red[grp * 8u + sg8] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t256 == 0u && grp < nr) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[grp * 8u + j];
      inv_tg[grp] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_LOOP_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (grp < nr) {
      const float iv = inv_tg[grp];
      threadgroup bfloat* yn = tg_buf + grp * INKLING_LOOP_H + t256;
      yn[0u]    = bfloat(x0 * iv); yn[256u]  = bfloat(x1 * iv); yn[512u]  = bfloat(x2 * iv);
      yn[768u]  = bfloat(x3 * iv); yn[1024u] = bfloat(x4 * iv); yn[1280u] = bfloat(x5 * iv);
      yn[1536u] = bfloat(x6 * iv); yn[1792u] = bfloat(x7 * iv); yn[2048u] = bfloat(x8 * iv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  float4 a0 = 0.0f, b0 = 0.0f, a1 = 0.0f, b1 = 0.0f, a2 = 0.0f, b2 = 0.0f;
  const size_t woff = size_t(r0) * (2u * INKLING_LOOP_H);
  const device bfloat* w0a = down0 + woff, *w0b = w0a + (2u * INKLING_LOOP_H);
  const device bfloat* w1a = down1 + woff, *w1b = w1a + (2u * INKLING_LOOP_H);
  const device bfloat* w2a = down2 + woff, *w2b = w2a + (2u * INKLING_LOOP_H);
  if (nr == 4u) {
    for (uint i = 8u * lane; i < INKLING_LOOP_H; i += 256u) {
      const threadgroup bfloat* vr0 = tg_buf + 0u * INKLING_LOOP_H + i;
      const threadgroup bfloat* vr1 = tg_buf + 1u * INKLING_LOOP_H + i;
      const threadgroup bfloat* vr2 = tg_buf + 2u * INKLING_LOOP_H + i;
      const threadgroup bfloat* vr3 = tg_buf + 3u * INKLING_LOOP_H + i;
      const float4 v0a = float4(*(const threadgroup bfloat4*)vr0), v0b = float4(*(const threadgroup bfloat4*)(vr0 + 4u));
      const float4 v1a = float4(*(const threadgroup bfloat4*)vr1), v1b = float4(*(const threadgroup bfloat4*)(vr1 + 4u));
      const float4 v2a = float4(*(const threadgroup bfloat4*)vr2), v2b = float4(*(const threadgroup bfloat4*)(vr2 + 4u));
      const float4 v3a = float4(*(const threadgroup bfloat4*)vr3), v3b = float4(*(const threadgroup bfloat4*)(vr3 + 4u));
      {
        const float4 wa0 = float4(*(const device bfloat4*)(w0a + i)), wa1 = float4(*(const device bfloat4*)(w0a + i + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(w0b + i)), wb1 = float4(*(const device bfloat4*)(w0b + i + 4u));
        a0.x += dot(wa0, v0a) + dot(wa1, v0b); b0.x += dot(wb0, v0a) + dot(wb1, v0b);
        a0.y += dot(wa0, v1a) + dot(wa1, v1b); b0.y += dot(wb0, v1a) + dot(wb1, v1b);
        a0.z += dot(wa0, v2a) + dot(wa1, v2b); b0.z += dot(wb0, v2a) + dot(wb1, v2b);
        a0.w += dot(wa0, v3a) + dot(wa1, v3b); b0.w += dot(wb0, v3a) + dot(wb1, v3b);
      }
      {
        const float4 wa0 = float4(*(const device bfloat4*)(w1a + i)), wa1 = float4(*(const device bfloat4*)(w1a + i + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(w1b + i)), wb1 = float4(*(const device bfloat4*)(w1b + i + 4u));
        a1.x += dot(wa0, v0a) + dot(wa1, v0b); b1.x += dot(wb0, v0a) + dot(wb1, v0b);
        a1.y += dot(wa0, v1a) + dot(wa1, v1b); b1.y += dot(wb0, v1a) + dot(wb1, v1b);
        a1.z += dot(wa0, v2a) + dot(wa1, v2b); b1.z += dot(wb0, v2a) + dot(wb1, v2b);
        a1.w += dot(wa0, v3a) + dot(wa1, v3b); b1.w += dot(wb0, v3a) + dot(wb1, v3b);
      }
      {
        const float4 wa0 = float4(*(const device bfloat4*)(w2a + i)), wa1 = float4(*(const device bfloat4*)(w2a + i + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(w2b + i)), wb1 = float4(*(const device bfloat4*)(w2b + i + 4u));
        a2.x += dot(wa0, v0a) + dot(wa1, v0b); b2.x += dot(wb0, v0a) + dot(wb1, v0b);
        a2.y += dot(wa0, v1a) + dot(wa1, v1b); b2.y += dot(wb0, v1a) + dot(wb1, v1b);
        a2.z += dot(wa0, v2a) + dot(wa1, v2b); b2.z += dot(wb0, v2a) + dot(wb1, v2b);
        a2.w += dot(wa0, v3a) + dot(wa1, v3b); b2.w += dot(wb0, v3a) + dot(wb1, v3b);
      }
    }
  } else {
    for (uint i = 8u * lane; i < INKLING_LOOP_H; i += 256u) {
      const float4 w0a0 = float4(*(const device bfloat4*)(w0a + i)), w0a1 = float4(*(const device bfloat4*)(w0a + i + 4u));
      const float4 w0b0 = float4(*(const device bfloat4*)(w0b + i)), w0b1 = float4(*(const device bfloat4*)(w0b + i + 4u));
      const float4 w1a0 = float4(*(const device bfloat4*)(w1a + i)), w1a1 = float4(*(const device bfloat4*)(w1a + i + 4u));
      const float4 w1b0 = float4(*(const device bfloat4*)(w1b + i)), w1b1 = float4(*(const device bfloat4*)(w1b + i + 4u));
      const float4 w2a0 = float4(*(const device bfloat4*)(w2a + i)), w2a1 = float4(*(const device bfloat4*)(w2a + i + 4u));
      const float4 w2b0 = float4(*(const device bfloat4*)(w2b + i)), w2b1 = float4(*(const device bfloat4*)(w2b + i + 4u));
      for (uint r = 0u; r < nr; ++r) {
        const threadgroup bfloat* vr = tg_buf + r * INKLING_LOOP_H + i;
        const float4 va = float4(*(const threadgroup bfloat4*)vr), vb = float4(*(const threadgroup bfloat4*)(vr + 4u));
        a0[r] += dot(w0a0, va) + dot(w0a1, vb); b0[r] += dot(w0b0, va) + dot(w0b1, vb);
        a1[r] += dot(w1a0, va) + dot(w1a1, vb); b1[r] += dot(w1b0, va) + dot(w1b1, vb);
        a2[r] += dot(w2a0, va) + dot(w2a1, vb); b2[r] += dot(w2b0, va) + dot(w2b1, vb);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint ro = 0u; ro < 3u; ++ro) {
    const device float* m = (ro == 0u) ? m0 : ((ro == 1u) ? m1 : m2);
    const device bfloat* wa = ((ro == 0u) ? w0a : ((ro == 1u) ? w1a : w2a)) + INKLING_LOOP_H;
    const device bfloat* wb = ((ro == 0u) ? w0b : ((ro == 1u) ? w1b : w2b)) + INKLING_LOOP_H;
    float4 ac = (ro == 0u) ? a0 : ((ro == 1u) ? a1 : a2);
    float4 bc = (ro == 0u) ? b0 : ((ro == 1u) ? b1 : b2);
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f, x8 = 0.0f;
    if (grp < nr) {
      const device float* mr = m + size_t(row0 + grp) * a.stride + t256;
      x0 = mr[0u];    x1 = mr[256u];  x2 = mr[512u];
      x3 = mr[768u];  x4 = mr[1024u]; x5 = mr[1280u];
      x6 = mr[1536u]; x7 = mr[1792u]; x8 = mr[2048u];
      float ss = 0.0f;
      ss += x0 * x0; ss += x1 * x1; ss += x2 * x2;
      ss += x3 * x3; ss += x4 * x4; ss += x5 * x5;
      ss += x6 * x6; ss += x7 * x7; ss += x8 * x8;
      const float rs = simd_sum(ss);
      if (lane == 0u) red[grp * 8u + sg8] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t256 == 0u && grp < nr) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[grp * 8u + j];
      inv_tg[grp] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_LOOP_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (grp < nr) {
      const float iv = inv_tg[grp];
      threadgroup bfloat* yn = tg_buf + grp * INKLING_LOOP_H + t256;
      yn[0u]    = bfloat(x0 * iv); yn[256u]  = bfloat(x1 * iv); yn[512u]  = bfloat(x2 * iv);
      yn[768u]  = bfloat(x3 * iv); yn[1024u] = bfloat(x4 * iv); yn[1280u] = bfloat(x5 * iv);
      yn[1536u] = bfloat(x6 * iv); yn[1792u] = bfloat(x7 * iv); yn[2048u] = bfloat(x8 * iv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nr == 4u) {
      for (uint i = 8u * lane; i < INKLING_LOOP_H; i += 256u) {
        const float4 wa0 = float4(*(const device bfloat4*)(wa + i)), wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(wb + i)), wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
        const threadgroup bfloat* vr0 = tg_buf + 0u * INKLING_LOOP_H + i;
        const float4 v0a = float4(*(const threadgroup bfloat4*)vr0), v0b = float4(*(const threadgroup bfloat4*)(vr0 + 4u));
        ac.x += dot(wa0, v0a) + dot(wa1, v0b); bc.x += dot(wb0, v0a) + dot(wb1, v0b);
        const threadgroup bfloat* vr1 = tg_buf + 1u * INKLING_LOOP_H + i;
        const float4 v1a = float4(*(const threadgroup bfloat4*)vr1), v1b = float4(*(const threadgroup bfloat4*)(vr1 + 4u));
        ac.y += dot(wa0, v1a) + dot(wa1, v1b); bc.y += dot(wb0, v1a) + dot(wb1, v1b);
        const threadgroup bfloat* vr2 = tg_buf + 2u * INKLING_LOOP_H + i;
        const float4 v2a = float4(*(const threadgroup bfloat4*)vr2), v2b = float4(*(const threadgroup bfloat4*)(vr2 + 4u));
        ac.z += dot(wa0, v2a) + dot(wa1, v2b); bc.z += dot(wb0, v2a) + dot(wb1, v2b);
        const threadgroup bfloat* vr3 = tg_buf + 3u * INKLING_LOOP_H + i;
        const float4 v3a = float4(*(const threadgroup bfloat4*)vr3), v3b = float4(*(const threadgroup bfloat4*)(vr3 + 4u));
        ac.w += dot(wa0, v3a) + dot(wa1, v3b); bc.w += dot(wb0, v3a) + dot(wb1, v3b);
      }
    } else {
      for (uint i = 8u * lane; i < INKLING_LOOP_H; i += 256u) {
        const float4 wa0 = float4(*(const device bfloat4*)(wa + i)), wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
        const float4 wb0 = float4(*(const device bfloat4*)(wb + i)), wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
        for (uint r = 0u; r < nr; ++r) {
          const threadgroup bfloat* vr = tg_buf + r * INKLING_LOOP_H + i;
          const float4 va = float4(*(const threadgroup bfloat4*)vr), vb = float4(*(const threadgroup bfloat4*)(vr + 4u));
          ac[r] += dot(wa0, va) + dot(wa1, vb); bc[r] += dot(wb0, va) + dot(wb1, vb);
        }
      }
    }
    device bfloat* zb = zeta + size_t(ro) * a.scratch_stride;
    for (uint r = 0u; r < nr; ++r) {
      device bfloat* dst = zb + size_t(row0 + r) * INKLING_LOOP_RANK + r0;
      const float s0 = simd_sum(ac[r]), s1 = simd_sum(bc[r]);
      if (lane == 0u) { dst[0] = bfloat(s0); dst[1] = bfloat(s1); }
    }
    if (ro < 2u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 64x96 tiled rank-64 blend (512 threads, 32 KiB XOR-swizzled TG); BF16*BF16 FMA is exact in FP32.
[[max_total_threads_per_threadgroup(512)]]
kernel void tf_inkling2_loop_blend_64x96(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]],
    const device bfloat* forget1 [[buffer(8)]], const device bfloat* forget2 [[buffer(9)]],
    const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]],
    device float* out1 [[buffer(14)]], device float* out2 [[buffer(15)]],
    constant InkLoopArgs& a [[buffer(16)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]]) {
  const uint d0 = tg.x * 96u, row0 = tg.y * 64u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  zeta += size_t(role) * a.scratch_stride;

  threadgroup bfloat4 sz[64][16], sf[96][16], sg_w[96][16];
  const uint zidx = t >> 3, zj = (t & 7u) * 2u;
  const uint g_r = row0 + zidx;
  const bfloat4 z4 = bfloat4(0.0bf);
  sz[zidx][zj]      = g_r < a.rows ? ((const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK))[zj] : z4;
  sz[zidx][zj + 1u] = g_r < a.rows ? ((const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK))[zj + 1u] : z4;
  #pragma unroll
  for (uint b = 0u; b < 3u; ++b) {
    const uint lin = b * 512u + t;
    const uint fr = lin >> 4, fj = lin & 15u, fsw = fr & 15u;
    sf[fr][fj ^ fsw]   = ((const device bfloat4*)(forget + size_t(d0 + fr) * INKLING_LOOP_RANK))[fj];
    sg_w[fr][fj ^ fsw] = ((const device bfloat4*)(gain + size_t(d0 + fr) * INKLING_LOOP_RANK))[fj];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  const uint dl = t & 31u, dsw = dl & 15u;
  const uint rl0 = (t >> 5) * 4u;
  if (row0 + rl0 >= a.rows) return;
  float4 fd0 = 0.0f, gd0 = 0.0f, fd1 = 0.0f, gd1 = 0.0f, fd2 = 0.0f, gd2 = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    const uint js = j ^ dsw;
    const float4 fv0 = float4(sf[dl][js]),       gv0 = float4(sg_w[dl][js]);
    const float4 fv1 = float4(sf[dl + 32u][js]), gv1 = float4(sg_w[dl + 32u][js]);
    const float4 fv2 = float4(sf[dl + 64u][js]), gv2 = float4(sg_w[dl + 64u][js]);
    const float4 z0 = float4(sz[rl0 + 0u][j]);
    const float4 z1 = float4(sz[rl0 + 1u][j]);
    const float4 z2 = float4(sz[rl0 + 2u][j]);
    const float4 z3 = float4(sz[rl0 + 3u][j]);
    const float4 zx = float4(z0.x, z1.x, z2.x, z3.x);
    const float4 zy = float4(z0.y, z1.y, z2.y, z3.y);
    const float4 zz = float4(z0.z, z1.z, z2.z, z3.z);
    const float4 zw = float4(z0.w, z1.w, z2.w, z3.w);
    fd0 = fma(fv0.w, zw, fma(fv0.z, zz, fma(fv0.y, zy, fma(fv0.x, zx, fd0))));
    gd0 = fma(gv0.w, zw, fma(gv0.z, zz, fma(gv0.y, zy, fma(gv0.x, zx, gd0))));
    fd1 = fma(fv1.w, zw, fma(fv1.z, zz, fma(fv1.y, zy, fma(fv1.x, zx, fd1))));
    gd1 = fma(gv1.w, zw, fma(gv1.z, zz, fma(gv1.y, zy, fma(gv1.x, zx, gd1))));
    fd2 = fma(fv2.w, zw, fma(fv2.z, zz, fma(fv2.y, zy, fma(fv2.x, zx, fd2))));
    gd2 = fma(gv2.w, zw, fma(gv2.z, zz, fma(gv2.y, zy, fma(gv2.x, zx, gd2))));
  }
  const uint dA = d0 + dl, dB = d0 + dl + 32u, dC = d0 + dl + 64u;
  const uint r0 = row0 + rl0;
  if (r0 + 3u < a.rows) {
    const size_t h_0 = size_t(r0 + 0u) * INKLING_LOOP_H, m_0 = size_t(r0 + 0u) * a.stride;
    const size_t h_1 = size_t(r0 + 1u) * INKLING_LOOP_H, m_1 = size_t(r0 + 1u) * a.stride;
    const size_t h_2 = size_t(r0 + 2u) * INKLING_LOOP_H, m_2 = size_t(r0 + 2u) * a.stride;
    const size_t h_3 = size_t(r0 + 3u) * INKLING_LOOP_H, m_3 = size_t(r0 + 3u) * a.stride;
    const float hA0 = h[h_0 + dA], hB0 = h[h_0 + dB], hC0 = h[h_0 + dC];
    const float mA0 = m[m_0 + dA], mB0 = m[m_0 + dB], mC0 = m[m_0 + dC];
    const float hA1 = h[h_1 + dA], hB1 = h[h_1 + dB], hC1 = h[h_1 + dC];
    const float mA1 = m[m_1 + dA], mB1 = m[m_1 + dB], mC1 = m[m_1 + dC];
    const float hA2 = h[h_2 + dA], hB2 = h[h_2 + dB], hC2 = h[h_2 + dC];
    const float mA2 = m[m_2 + dA], mB2 = m[m_2 + dB], mC2 = m[m_2 + dC];
    const float hA3 = h[h_3 + dA], hB3 = h[h_3 + dB], hC3 = h[h_3 + dC];
    const float mA3 = m[m_3 + dA], mB3 = m[m_3 + dB], mC3 = m[m_3 + dC];
    out[h_0 + dA] = inkling2_loop_blend_step4(fd0.x, gd0.x, hA0, mA0);
    out[h_0 + dB] = inkling2_loop_blend_step4(fd1.x, gd1.x, hB0, mB0);
    out[h_0 + dC] = inkling2_loop_blend_step4(fd2.x, gd2.x, hC0, mC0);
    out[h_1 + dA] = inkling2_loop_blend_step4(fd0.y, gd0.y, hA1, mA1);
    out[h_1 + dB] = inkling2_loop_blend_step4(fd1.y, gd1.y, hB1, mB1);
    out[h_1 + dC] = inkling2_loop_blend_step4(fd2.y, gd2.y, hC1, mC1);
    out[h_2 + dA] = inkling2_loop_blend_step4(fd0.z, gd0.z, hA2, mA2);
    out[h_2 + dB] = inkling2_loop_blend_step4(fd1.z, gd1.z, hB2, mB2);
    out[h_2 + dC] = inkling2_loop_blend_step4(fd2.z, gd2.z, hC2, mC2);
    out[h_3 + dA] = inkling2_loop_blend_step4(fd0.w, gd0.w, hA3, mA3);
    out[h_3 + dB] = inkling2_loop_blend_step4(fd1.w, gd1.w, hB3, mB3);
    out[h_3 + dC] = inkling2_loop_blend_step4(fd2.w, gd2.w, hC3, mC3);
  } else {
    for (uint i = 0u; i < 4u; ++i) {
      const uint gr = r0 + i;
      if (gr < a.rows) {
        const size_t ho = size_t(gr) * INKLING_LOOP_H, mo = size_t(gr) * a.stride;
        out[ho + dA] = inkling2_loop_blend_step4(fd0[i], gd0[i], h[ho + dA], m[mo + dA]);
        out[ho + dB] = inkling2_loop_blend_step4(fd1[i], gd1[i], h[ho + dB], m[mo + dB]);
        out[ho + dC] = inkling2_loop_blend_step4(fd2[i], gd2[i], h[ho + dC], m[mo + dC]);
      }
    }
  }
}
