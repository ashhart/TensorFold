// Prefill loop controller kernels preserving exact binary32 reduction orders under fp contract(off).


template <bool OTF>
static inline void inkling2_loop_gates_zeta_r4_impl(
    const device float* h, const device float* m,
    const device bfloat* bank0, const device bfloat* bank1,
    const device float* inv, const device float2* msg_w,
    const device bfloat* down, device bfloat* zb,
    threadgroup bfloat4* tg_b4, threadgroup float* red, threadgroup float* inv_tg,
    constant InkLoopArgs& a, uint row0, uint role, uint t, uint sg, uint lane) {
  const uint nr = min(4u, a.rows - row0);
  const uint grp = sg >> 3, t256 = t & 255u, sg8 = sg & 7u;
  const uint w_lane = t256 >> 3, w_half = (t256 >> 2) & 1u, w_sub = t256 & 3u;
  const uint r0 = sg * 2u;
  const device bfloat* wa = down + size_t(r0) * (2u * INKLING_LOOP_H);
  const device bfloat* wb = wa + (2u * INKLING_LOOP_H);
  float4 acc0 = 0.0f, acc1 = 0.0f;

  for (uint phase = 0u; phase < 2u; ++phase) {
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f, x8 = 0.0f;
    if (grp < nr) {
      if (OTF && phase == 1u) {
        const uint row = row0 + grp;
        const device bfloat* b0p = bank0 + size_t(row) * INKLING_LOOP_H + t256;
        const device bfloat* b1p = bank1 + size_t(row) * INKLING_LOOP_H + t256;
        const float inv0 = inv[size_t(row) * 2u], inv1 = inv[size_t(row) * 2u + 1u];
        const float2 mw = msg_w[size_t(row) * INKLING_LOOP_MESSAGES + a.stride + role];
        x0 = mw.x * (float(b0p[0u]) * inv0)    + mw.y * (float(b1p[0u]) * inv1);
        x1 = mw.x * (float(b0p[256u]) * inv0)  + mw.y * (float(b1p[256u]) * inv1);
        x2 = mw.x * (float(b0p[512u]) * inv0)  + mw.y * (float(b1p[512u]) * inv1);
        x3 = mw.x * (float(b0p[768u]) * inv0)  + mw.y * (float(b1p[768u]) * inv1);
        x4 = mw.x * (float(b0p[1024u]) * inv0) + mw.y * (float(b1p[1024u]) * inv1);
        x5 = mw.x * (float(b0p[1280u]) * inv0) + mw.y * (float(b1p[1280u]) * inv1);
        x6 = mw.x * (float(b0p[1536u]) * inv0) + mw.y * (float(b1p[1536u]) * inv1);
        x7 = mw.x * (float(b0p[1792u]) * inv0) + mw.y * (float(b1p[1792u]) * inv1);
        x8 = mw.x * (float(b0p[2048u]) * inv0) + mw.y * (float(b1p[2048u]) * inv1);
      } else {
        const device float* src = (phase == 0u) ? h : m;
        const uint stride = (phase == 0u) ? INKLING_LOOP_H : a.stride;
        const device float* sr = src + size_t(row0 + grp) * stride + t256;
        x0 = sr[0u];    x1 = sr[256u];  x2 = sr[512u];
        x3 = sr[768u];  x4 = sr[1024u]; x5 = sr[1280u];
        x6 = sr[1536u]; x7 = sr[1792u]; x8 = sr[2048u];
      }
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
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  inkling2_loop_gates_zeta_r4_impl<false>(
      h, m, nullptr, nullptr, nullptr, nullptr, down, zeta + size_t(role) * a.scratch_stride,
      tg_b4, red, inv_tg, a, row0, role, t, sg, lane);
}

// 4-row split-phase fused gates + zeta evaluating messages on the fly from SLC-hot bank0/bank1 (0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_inkling2_loop_gates_zeta_r4_otf(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device bfloat* bank0 [[buffer(3)]],
    const device bfloat* bank1 [[buffer(4)]], const device float* inv [[buffer(5)]],
    const device float2* msg_w [[buffer(6)]], const device bfloat* down0 [[buffer(7)]],
    const device bfloat* down1 [[buffer(8)]], const device bfloat* down2 [[buffer(9)]],
    device bfloat* zeta [[buffer(10)]], constant InkLoopArgs& a [[buffer(11)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat4 tg_b4[4u * 9u * 2u * 32u];
  threadgroup float red[32], inv_tg[4];
  const uint row0 = tg.x * 4u, role = tg.z;
  if (row0 >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  inkling2_loop_gates_zeta_r4_impl<true>(
      h, nullptr, bank0, bank1, inv, msg_w, down, zeta + size_t(role) * a.scratch_stride,
      tg_b4, red, inv_tg, a, row0, role, t, sg, lane);
}

template <bool OTF>
static inline void inkling2_loop_gates_zeta_r4_sh3_impl(
    const device float* h0, const device float* m0, const device float* m1, const device float* m2,
    const device bfloat* bank0, const device bfloat* bank1,
    const device float* inv, const device float2* msg_w,
    const device bfloat* down0, const device bfloat* down1, const device bfloat* down2,
    device bfloat* zeta, threadgroup bfloat* tg_buf, threadgroup float* red, threadgroup float* inv_tg,
    constant InkLoopArgs& a, uint row0, uint t, uint sg, uint lane) {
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
    const device bfloat* wa = ((ro == 0u) ? w0a : ((ro == 1u) ? w1a : w2a)) + INKLING_LOOP_H;
    const device bfloat* wb = ((ro == 0u) ? w0b : ((ro == 1u) ? w1b : w2b)) + INKLING_LOOP_H;
    float4 ac = (ro == 0u) ? a0 : ((ro == 1u) ? a1 : a2);
    float4 bc = (ro == 0u) ? b0 : ((ro == 1u) ? b1 : b2);
    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f, x4 = 0.0f, x5 = 0.0f, x6 = 0.0f, x7 = 0.0f, x8 = 0.0f;
    if (grp < nr) {
      if (OTF) {
        const uint row = row0 + grp;
        const device bfloat* b0p = bank0 + size_t(row) * INKLING_LOOP_H + t256;
        const device bfloat* b1p = bank1 + size_t(row) * INKLING_LOOP_H + t256;
        const float inv0 = inv[size_t(row) * 2u], inv1 = inv[size_t(row) * 2u + 1u];
        const float2 mw = msg_w[size_t(row) * INKLING_LOOP_MESSAGES + a.stride + ro];
        x0 = mw.x * (float(b0p[0u]) * inv0) + mw.y * (float(b1p[0u]) * inv1);
        x1 = mw.x * (float(b0p[256u]) * inv0) + mw.y * (float(b1p[256u]) * inv1);
        x2 = mw.x * (float(b0p[512u]) * inv0) + mw.y * (float(b1p[512u]) * inv1);
        x3 = mw.x * (float(b0p[768u]) * inv0) + mw.y * (float(b1p[768u]) * inv1);
        x4 = mw.x * (float(b0p[1024u]) * inv0) + mw.y * (float(b1p[1024u]) * inv1);
        x5 = mw.x * (float(b0p[1280u]) * inv0) + mw.y * (float(b1p[1280u]) * inv1);
        x6 = mw.x * (float(b0p[1536u]) * inv0) + mw.y * (float(b1p[1536u]) * inv1);
        x7 = mw.x * (float(b0p[1792u]) * inv0) + mw.y * (float(b1p[1792u]) * inv1);
        x8 = mw.x * (float(b0p[2048u]) * inv0) + mw.y * (float(b1p[2048u]) * inv1);
      } else {
        const device float* m = (ro == 0u) ? m0 : ((ro == 1u) ? m1 : m2);
        const device float* mr = m + size_t(row0 + grp) * a.stride + t256;
        x0 = mr[0u];    x1 = mr[256u];  x2 = mr[512u];
        x3 = mr[768u];  x4 = mr[1024u]; x5 = mr[1280u];
        x6 = mr[1536u]; x7 = mr[1792u]; x8 = mr[2048u];
      }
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
  inkling2_loop_gates_zeta_r4_sh3_impl<false>(
      h0, m0, m1, m2, nullptr, nullptr, nullptr, nullptr, down0, down1, down2, zeta,
      tg_buf, red, inv_tg, a, row0, t, sg, lane);
}

// Shared-h 3-role fused gates + zeta reading bank0/bank1 once across Q/K/V on the fly (0-ULP).
[[max_total_threads_per_threadgroup(1024)]]
kernel void tf_inkling2_loop_gates_zeta_r4_sh3_otf(
    const device float* h0 [[buffer(0)]], const device bfloat* bank0 [[buffer(1)]],
    const device bfloat* bank1 [[buffer(2)]], const device float* inv [[buffer(3)]],
    const device float2* msg_w [[buffer(4)]], const device bfloat* down0 [[buffer(5)]],
    const device bfloat* down1 [[buffer(6)]], const device bfloat* down2 [[buffer(7)]],
    device bfloat* zeta [[buffer(8)]], constant InkLoopArgs& a [[buffer(9)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_buf[4u * INKLING_LOOP_H];
  threadgroup float red[32], inv_tg[4];
  const uint row0 = tg.x * 4u;
  if (row0 >= a.rows) return;
  inkling2_loop_gates_zeta_r4_sh3_impl<true>(
      h0, nullptr, nullptr, nullptr, bank0, bank1, inv, msg_w, down0, down1, down2, zeta,
      tg_buf, red, inv_tg, a, row0, t, sg, lane);
}

