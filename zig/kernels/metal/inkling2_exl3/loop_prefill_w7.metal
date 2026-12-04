//! Prefill loop controller kernels (TF_INK_PREFILL_LOOP_W7): 16-row 0-TG zeta + bank-conflict-free 6.4KB blend (0-ULP).

// 16 rows x 16 ranks per TG (2 ranks/SG, 0 B TG, 8x less down weight traffic, exact simd_sum order).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_zeta_wide16(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant InkLoopArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint r0 = tg.x * 16u + sg * 2u;
  const uint row0 = tg.y * 16u, role = tg.z;
  if (r0 >= INKLING_LOOP_RANK || row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(16u, a.rows - row0);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const device bfloat* xb = normalized + size_t(role) * a.scratch_stride + size_t(row0) * (2u * INKLING_LOOP_H);
  const device bfloat* wa = down + size_t(r0) * (2u * INKLING_LOOP_H);
  const device bfloat* wb = wa + (2u * INKLING_LOOP_H);
  zeta += size_t(role) * a.scratch_stride;
  float acc0[16], acc1[16];
  for (uint r = 0u; r < 16u; ++r) { acc0[r] = 0.0f; acc1[r] = 0.0f; }
  if (nr == 16u) {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      const float4 wa0 = float4(*(const device bfloat4*)(wa + i));
      const float4 wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
      const float4 wb0 = float4(*(const device bfloat4*)(wb + i));
      const float4 wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
      for (uint r = 0u; r < 16u; ++r) {
        const device bfloat* xr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)xr);
        const float4 v1 = float4(*(const device bfloat4*)(xr + 4u));
        acc0[r] += dot(wa0, v0) + dot(wa1, v1);
        acc1[r] += dot(wb0, v0) + dot(wb1, v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      const float4 wa0 = float4(*(const device bfloat4*)(wa + i));
      const float4 wa1 = float4(*(const device bfloat4*)(wa + i + 4u));
      const float4 wb0 = float4(*(const device bfloat4*)(wb + i));
      const float4 wb1 = float4(*(const device bfloat4*)(wb + i + 4u));
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* xr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)xr);
        const float4 v1 = float4(*(const device bfloat4*)(xr + 4u));
        acc0[r] += dot(wa0, v0) + dot(wa1, v1);
        acc1[r] += dot(wb0, v0) + dot(wb1, v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    const float s0 = simd_sum(acc0[r]);
    const float s1 = simd_sum(acc1[r]);
    if (lane == 0u) {
      zeta[(row0 + r) * INKLING_LOOP_RANK + r0] = bfloat(s0);
      zeta[(row0 + r) * INKLING_LOOP_RANK + r0 + 1u] = bfloat(s1);
    }
  }
}

// Bank-conflict-free 16x16 tiled blend (6.375 KB TG, stride 68, bfloat4 TG loads, 2-row weight reuse, 0-ULP).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_loop_blend_w7(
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
  const uint d0 = tg.x * 16u, row0 = tg.y * 16u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  zeta += size_t(role) * a.scratch_stride;
  threadgroup bfloat sz[16][68];
  threadgroup bfloat sf[16][68];
  threadgroup bfloat sg_w[16][68];
  const uint lr = t >> 3;
  const uint lc = (t & 7u) * 8u;
  const uint g_row = row0 + lr;
  const uint g_d = d0 + lr;
  const bfloat4 z4 = bfloat4(bfloat(0.0f));
  *(threadgroup bfloat4*)(&sz[lr][lc]) = g_row < a.rows ? *(const device bfloat4*)(zeta + size_t(g_row) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sz[lr][lc + 4u]) = g_row < a.rows ? *(const device bfloat4*)(zeta + size_t(g_row) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sf[lr][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sf[lr][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sg_w[lr][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = t & 15u;
  const uint d = d0 + dl;
  if (d >= INKLING_LOOP_H) return;
  const uint rl0 = (t >> 4) * 2u;
  const uint r_a = row0 + rl0;
  const uint r_b = r_a + 1u;
  if (r_a >= a.rows) return;
  const bool has_b = r_b < a.rows;
  float fdot0 = 0.0f, gdot0 = 0.0f, fdot1 = 0.0f, gdot1 = 0.0f;
  for (uint r = 0u; r < INKLING_LOOP_RANK; r += 4u) {
    const float4 fv = float4(*(threadgroup bfloat4*)(&sf[dl][r]));
    const float4 gv = float4(*(threadgroup bfloat4*)(&sg_w[dl][r]));
    const float4 za = float4(*(threadgroup bfloat4*)(&sz[rl0][r]));
    fdot0 += fv.x * za.x; fdot0 += fv.y * za.y; fdot0 += fv.z * za.z; fdot0 += fv.w * za.w;
    gdot0 += gv.x * za.x; gdot0 += gv.y * za.y; gdot0 += gv.z * za.z; gdot0 += gv.w * za.w;
    if (has_b) {
      const float4 zb = float4(*(threadgroup bfloat4*)(&sz[rl0 + 1u][r]));
      fdot1 += fv.x * zb.x; fdot1 += fv.y * zb.y; fdot1 += fv.z * zb.z; fdot1 += fv.w * zb.w;
      gdot1 += gv.x * zb.x; gdot1 += gv.y * zb.y; gdot1 += gv.z * zb.z; gdot1 += gv.w * zb.w;
    }
  }
  {
    const float f = precise::tanh(fdot0);
    const float g = precise::tanh(gdot0);
    const float keep = 1.0f - f;
    out[size_t(r_a) * INKLING_LOOP_H + d] = keep * h[size_t(r_a) * INKLING_LOOP_H + d] + g * m[size_t(r_a) * a.stride + d];
  }
  if (has_b) {
    const float f = precise::tanh(fdot1);
    const float g = precise::tanh(gdot1);
    const float keep = 1.0f - f;
    out[size_t(r_b) * INKLING_LOOP_H + d] = keep * h[size_t(r_b) * INKLING_LOOP_H + d] + g * m[size_t(r_b) * a.stride + d];
  }
}

// 8-entry-per-TG cross-pass messages reusing bank0/bank1 registers (0-ULP match to tf_inkling2_loop_messages, 80 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_messages_w7(
    const device bfloat* bank0 [[buffer(0)]], const device bfloat* bank1 [[buffer(1)]],
    const device float* q_mlp [[buffer(2)]], const device float* kv [[buffer(3)]],
    const device float* inv [[buffer(4)]], device float* out [[buffer(5)]],
    constant InkLoopArgs& a [[buffer(6)]],
    uint t [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x, grp = tg.y;
  if (row >= a.rows || grp >= 6u) return;
  const device bfloat* b0p = bank0 + size_t(row) * INKLING_LOOP_H;
  const device bfloat* b1p = bank1 + size_t(row) * INKLING_LOOP_H;
  const float inv0 = inv[row * 2u], inv1 = inv[row * 2u + 1u];
  float b0[9], b1[9];
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    b0[k] = float(b0p[d]) * inv0;
    b1[k] = float(b1p[d]) * inv1;
  }
  threadgroup float dots[16], weights[4];
  const uint sg = t / 32u;
  for (uint e = 0u; e < 8u; ++e) {
    const uint entry = grp * 8u + e;
    const uint layer = entry / 4u;
    const uint role = entry - 4u * layer;
    const device float* queries = (role == 0u || role == 3u) ? q_mlp : kv;
    const device float* query = queries + size_t(2u * layer + (role >= 2u ? 1u : 0u)) * INKLING_LOOP_H;
    float dot0 = 0.0f, dot1 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const float qv = query[t + k * 256u];
      dot0 += qv * b0[k];
      dot1 += qv * b1[k];
    }
    const float r0 = simd_sum(dot0), r1 = simd_sum(dot1);
    if (lane == 0u) {
      dots[sg] = r0;
      dots[8u + sg] = r1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t == 0u) {
      float logits[2];
      float peak = -INFINITY;
      for (uint s = 0u; s < 2u; ++s) {
        float dot = 0.0f;
        for (uint j = 0u; j < 8u; ++j) dot += dots[s * 8u + j];
        weights[s] = dot * INKLING_LOOP_SCALE;
        logits[s] = weights[s];
        peak = max(peak, logits[s]);
      }
      float den = 0.0f;
      for (uint s = 0u; s < 2u; ++s) {
        weights[s] = precise::exp(logits[s] - peak);
        den += weights[s];
      }
      for (uint s = 0u; s < 2u; ++s) weights[s] = precise::divide(weights[s], den);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float w0 = weights[0], w1 = weights[1];
    device float* dst = out + (size_t(row) * INKLING_LOOP_MESSAGES + entry) * INKLING_LOOP_H;
    for (uint k = 0u; k < 9u; ++k) dst[t + k * 256u] = w0 * b0[k] + w1 * b1[k];
    if (e + 1u < 8u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 1-TG-per-row fused RMS + 48-entry message weights (float2 w0,w1) for OTF prefill (0-ULP, 264 B TG).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_messages_weights(
    const device bfloat* bank0 [[buffer(0)]], const device bfloat* bank1 [[buffer(1)]],
    const device float* q_mlp [[buffer(2)]], const device float* kv [[buffer(3)]],
    device float* inv [[buffer(4)]], device float2* msg_w [[buffer(5)]],
    constant InkLoopArgs& a [[buffer(6)]],
    uint t [[thread_index_in_threadgroup]], uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row = tg.x;
  if (row >= a.rows) return;
  const device bfloat* b0p = bank0 + size_t(row) * INKLING_LOOP_H;
  const device bfloat* b1p = bank1 + size_t(row) * INKLING_LOOP_H;
  float b0[9], b1[9];
  float ss0 = 0.0f, ss1 = 0.0f;
  for (uint k = 0u; k < 9u; ++k) {
    const uint d = t + k * 256u;
    const float x0 = float(b0p[d]), x1 = float(b1p[d]);
    b0[k] = x0;
    b1[k] = x1;
    ss0 += x0 * x0;
    ss1 += x1 * x1;
  }
  threadgroup float dots[64], inv_tg[2];
  const uint sg = t / 32u;
  const float sr0 = simd_sum(ss0), sr1 = simd_sum(ss1);
  if (lane == 0u) {
    dots[sg] = sr0;
    dots[8u + sg] = sr1;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t < 2u) {
    float ss = 0.0f;
    for (uint j = 0u; j < 8u; ++j) ss += dots[t * 8u + j];
    const float iv = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_LOOP_EPS);
    inv_tg[t] = iv;
    inv[size_t(row) * 2u + t] = iv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv0 = inv_tg[0], inv1 = inv_tg[1];
  for (uint k = 0u; k < 9u; ++k) {
    b0[k] = b0[k] * inv0;
    b1[k] = b1[k] * inv1;
  }
  device float2* dst = msg_w + size_t(row) * INKLING_LOOP_MESSAGES;
  for (uint layer = 0u; layer < 12u; ++layer) {
    const device float* qp0 = q_mlp + size_t(2u * layer) * INKLING_LOOP_H;
    const device float* qp1 = kv + size_t(2u * layer) * INKLING_LOOP_H;
    const device float* qp2 = qp1 + INKLING_LOOP_H;
    const device float* qp3 = qp0 + INKLING_LOOP_H;
    float d00 = 0.0f, d01 = 0.0f, d10 = 0.0f, d11 = 0.0f;
    float d20 = 0.0f, d21 = 0.0f, d30 = 0.0f, d31 = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const float v0 = b0[k], v1 = b1[k];
      const float q0 = qp0[d], q1 = qp1[d], q2 = qp2[d], q3 = qp3[d];
      d00 += q0 * v0; d01 += q0 * v1;
      d10 += q1 * v0; d11 += q1 * v1;
      d20 += q2 * v0; d21 += q2 * v1;
      d30 += q3 * v0; d31 += q3 * v1;
    }
    const float r00 = simd_sum(d00), r01 = simd_sum(d01);
    const float r10 = simd_sum(d10), r11 = simd_sum(d11);
    const float r20 = simd_sum(d20), r21 = simd_sum(d21);
    const float r30 = simd_sum(d30), r31 = simd_sum(d31);
    if (lane == 0u) {
      dots[0u * 16u + sg] = r00; dots[0u * 16u + 8u + sg] = r01;
      dots[1u * 16u + sg] = r10; dots[1u * 16u + 8u + sg] = r11;
      dots[2u * 16u + sg] = r20; dots[2u * 16u + 8u + sg] = r21;
      dots[3u * 16u + sg] = r30; dots[3u * 16u + 8u + sg] = r31;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 4u) {
      const uint base = t * 16u;
      float s0 = 0.0f, s1 = 0.0f;
      for (uint j = 0u; j < 8u; ++j) {
        s0 += dots[base + j];
        s1 += dots[base + 8u + j];
      }
      const float l0 = s0 * INKLING_LOOP_SCALE;
      const float l1 = s1 * INKLING_LOOP_SCALE;
      const float peak = max(max(-INFINITY, l0), l1);
      const float e0 = precise::exp(l0 - peak);
      const float e1 = precise::exp(l1 - peak);
      const float den = e0 + e1;
      dst[layer * 4u + t] = float2(precise::divide(e0, den), precise::divide(e1, den));
    }
    if (layer + 1u < 12u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// 8-row x 16-rank 0 B TG down projection into zeta (4 SGs x 4 ranks, static 8-row unroll, 0-ULP match).
[[max_total_threads_per_threadgroup(128)]]
kernel void tf_inkling2_loop_zeta_8x16(
    const device bfloat* normalized [[buffer(0)]], const device bfloat* down0 [[buffer(1)]],
    const device bfloat* down1 [[buffer(2)]], const device bfloat* down2 [[buffer(3)]],
    device bfloat* zeta [[buffer(4)]], constant InkLoopArgs& a [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint role = tg.z, row0 = tg.y * 8u, r0 = tg.x * 16u + sg * 4u;
  if (role >= a.roles || row0 >= a.rows || r0 >= INKLING_LOOP_RANK) return;
  const uint nr = min(8u, a.rows - row0);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  const device bfloat* xb = normalized + size_t(role) * a.scratch_stride + size_t(row0) * (2u * INKLING_LOOP_H);
  device bfloat* zb = zeta + size_t(role) * a.scratch_stride;
  float acc[4][8];
  for (uint e = 0u; e < 4u; ++e) for (uint r = 0u; r < 8u; ++r) acc[e][r] = 0.0f;
  if (nr == 8u) {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      float4 w0[4], w1[4];
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 4u; ++e) {
        const device bfloat* wp = down + size_t(r0 + e) * (2u * INKLING_LOOP_H) + i;
        w0[e] = float4(*(const device bfloat4*)wp);
        w1[e] = float4(*(const device bfloat4*)(wp + 4u));
      }
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < 8u; ++r) {
        const device bfloat* vr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    }
  } else {
    for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
      float4 w0[4], w1[4];
      #pragma clang loop unroll(full)
      for (uint e = 0u; e < 4u; ++e) {
        const device bfloat* wp = down + size_t(r0 + e) * (2u * INKLING_LOOP_H) + i;
        w0[e] = float4(*(const device bfloat4*)wp);
        w1[e] = float4(*(const device bfloat4*)(wp + 4u));
      }
      for (uint r = 0u; r < nr; ++r) {
        const device bfloat* vr = xb + size_t(r) * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*(const device bfloat4*)vr);
        const float4 v1 = float4(*(const device bfloat4*)(vr + 4u));
        #pragma clang loop unroll(full)
        for (uint e = 0u; e < 4u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    device bfloat* dst = zb + size_t(row0 + r) * INKLING_LOOP_RANK + r0;
    for (uint e = 0u; e < 4u; ++e) {
      const float s = simd_sum(acc[e][r]);
      if (lane == 0u) dst[e] = bfloat(s);
    }
  }
}

// 32x32 tiled blend (13056 B TG, 128 B coalesced h/m/out, 4 rows/thread, 0-ULP match to tf_inkling2_loop_blend).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_blend_32x32(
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
  const uint d0 = tg.x * 32u, row0 = tg.y * 32u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* forget = (role == 0u) ? forget0 : ((role == 1u) ? forget1 : forget2);
  const device bfloat* gain = (role == 0u) ? gain0 : ((role == 1u) ? gain1 : gain2);
  device float* out = (role == 0u) ? out0 : ((role == 1u) ? out1 : out2);
  zeta += size_t(role) * a.scratch_stride;
  threadgroup bfloat sz[32][68], sf[32][68], sg_w[32][68];
  const uint idx = t >> 3, lc = (t & 7u) * 8u;
  const uint g_r = row0 + idx, g_d = d0 + idx;
  const bfloat4 z4 = bfloat4(0.0bf);
  *(threadgroup bfloat4*)(&sz[idx][lc]) = g_r < a.rows ? *(const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sz[idx][lc + 4u]) = g_r < a.rows ? *(const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sf[idx][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sf[idx][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(forget + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  *(threadgroup bfloat4*)(&sg_w[idx][lc]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc) : z4;
  *(threadgroup bfloat4*)(&sg_w[idx][lc + 4u]) = g_d < INKLING_LOOP_H ? *(const device bfloat4*)(gain + size_t(g_d) * INKLING_LOOP_RANK + lc + 4u) : z4;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = t & 31u, d = d0 + dl;
  if (d >= INKLING_LOOP_H) return;
  const uint rl0 = (t >> 5) * 4u;
  if (row0 + rl0 >= a.rows) return;
  float fd[4] = { 0.0f, 0.0f, 0.0f, 0.0f }, gd[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  for (uint r = 0u; r < INKLING_LOOP_RANK; r += 4u) {
    const float4 fv = float4(*(threadgroup bfloat4*)(&sf[dl][r]));
    const float4 gv = float4(*(threadgroup bfloat4*)(&sg_w[dl][r]));
    for (uint j = 0u; j < 4u; ++j) {
      const float4 zv = float4(*(threadgroup bfloat4*)(&sz[rl0 + j][r]));
      fd[j] += fv.x * zv.x; fd[j] += fv.y * zv.y; fd[j] += fv.z * zv.z; fd[j] += fv.w * zv.w;
      gd[j] += gv.x * zv.x; gd[j] += gv.y * zv.y; gd[j] += gv.z * zv.z; gd[j] += gv.w * zv.w;
    }
  }
  for (uint j = 0u; j < 4u; ++j) {
    const uint gr = row0 + rl0 + j;
    if (gr < a.rows) {
      const float f = precise::tanh(fd[j]);
      const float g = precise::tanh(gd[j]);
      const float keep = 1.0f - f;
      out[size_t(gr) * INKLING_LOOP_H + d] = keep * h[size_t(gr) * INKLING_LOOP_H + d] + g * m[size_t(gr) * a.stride + d];
    }
  }
}

// Fused 3-row gates RMSNorm + 64-rank zeta in threadgroup memory (0-ULP exact).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_inkling2_loop_gates_zeta_r3(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]],
    const device float* h2 [[buffer(2)]], const device float* m0 [[buffer(3)]],
    const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* down0 [[buffer(6)]], const device bfloat* down1 [[buffer(7)]],
    const device bfloat* down2 [[buffer(8)]], device bfloat* zeta [[buffer(9)]],
    constant InkLoopArgs& a [[buffer(10)]], uint3 tg [[threadgroup_position_in_grid]],
    uint t [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat tg_norm[3u * 2u * INKLING_LOOP_H];
  threadgroup float red[16], inv_tg[4];
  const uint row0 = tg.x * 3u, role = tg.z;
  if (row0 >= a.rows || role >= a.roles) return;
  const uint nr = min(3u, a.rows - row0);
  const device float* h = (role == 0u) ? h0 : ((role == 1u) ? h1 : h2);
  const device float* m = (role == 0u) ? m0 : ((role == 1u) ? m1 : m2);
  const device bfloat* down = (role == 0u) ? down0 : ((role == 1u) ? down1 : down2);
  device bfloat* zb = zeta + size_t(role) * a.scratch_stride;

  for (uint rr = 0u; rr < nr; ++rr) {
    const device float* hr = h + size_t(row0 + rr) * INKLING_LOOP_H;
    const device float* mr = m + size_t(row0 + rr) * a.stride;
    float hv[9], mv[9];
    float h_ss = 0.0f, m_ss = 0.0f;
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      const float hx = hr[d], mx = mr[d];
      hv[k] = hx;
      mv[k] = mx;
      h_ss += hx * hx;
      m_ss += mx * mx;
    }
    const float hr_s = simd_sum(h_ss), mr_s = simd_sum(m_ss);
    if (lane == 0u) {
      red[sg] = hr_s;
      red[8u + sg] = mr_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < 2u) {
      float ss = 0.0f;
      for (uint j = 0u; j < 8u; ++j) ss += red[t * 8u + j];
      inv_tg[t] = precise::rsqrt(precise::divide(ss, 2304.0f) + INKLING_LOOP_EPS);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float ih = inv_tg[0], im = inv_tg[1];
    threadgroup bfloat* yn = tg_norm + rr * (2u * INKLING_LOOP_H);
    for (uint k = 0u; k < 9u; ++k) {
      const uint d = t + k * 256u;
      yn[d] = bfloat(hv[k] * ih);
      yn[INKLING_LOOP_H + d] = bfloat(mv[k] * im);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint r0 = sg * 8u;
  float acc[8][3];
#pragma unroll
  for (uint e = 0u; e < 8u; ++e) {
#pragma unroll
    for (uint r = 0u; r < 3u; ++r) acc[e][r] = 0.0f;
  }
  for (uint i = 8u * lane; i < 2u * INKLING_LOOP_H; i += 256u) {
    float4 w0[8], w1[8];
#pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
      const device bfloat* wp = down + size_t(r0 + e) * (2u * INKLING_LOOP_H) + i;
      w0[e] = float4(*reinterpret_cast<const device bfloat4*>(wp));
      w1[e] = float4(*reinterpret_cast<const device bfloat4*>(wp + 4u));
    }
    if (nr == 3u) {
#pragma unroll
      for (uint r = 0u; r < 3u; ++r) {
        const threadgroup bfloat* vr = tg_norm + r * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*reinterpret_cast<const threadgroup bfloat4*>(vr));
        const float4 v1 = float4(*reinterpret_cast<const threadgroup bfloat4*>(vr + 4u));
#pragma unroll
        for (uint e = 0u; e < 8u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    } else {
      for (uint r = 0u; r < nr; ++r) {
        const threadgroup bfloat* vr = tg_norm + r * (2u * INKLING_LOOP_H) + i;
        const float4 v0 = float4(*reinterpret_cast<const threadgroup bfloat4*>(vr));
        const float4 v1 = float4(*reinterpret_cast<const threadgroup bfloat4*>(vr + 4u));
#pragma unroll
        for (uint e = 0u; e < 8u; ++e) acc[e][r] += dot(w0[e], v0) + dot(w1[e], v1);
      }
    }
  }
  for (uint r = 0u; r < nr; ++r) {
    device bfloat* dst = zb + size_t(row0 + r) * INKLING_LOOP_RANK + r0;
#pragma unroll
    for (uint e = 0u; e < 8u; ++e) {
      const float s = simd_sum(acc[e][r]);
      if (lane == 0u) dst[e] = bfloat(s);
    }
  }
}


static inline float inkling2_loop_blend_step4(float fdot, float gdot, float hv, float mv) {
  const float f = precise::tanh(fdot), g = precise::tanh(gdot);
  const float keep = 1.0f - f, left = keep * hv, right = g * mv;
  return left + right;
}
template <bool OTF>
static inline void inkling2_loop_blend_64x96_impl(
    const device float* h, const device float* m, const device bfloat* bank0, const device bfloat* bank1,
    const device float* inv, const device float2* msg_w, const device bfloat* zeta, const device bfloat* forget,
    const device bfloat* gain, device float* out, threadgroup bfloat4 (*sz)[16], threadgroup bfloat4 (*sf)[16],
    threadgroup bfloat4 (*sg_w)[16], constant InkLoopArgs& a, uint d0, uint row0, uint role, uint t) {
  const uint zidx = t >> 3, zj = (t & 7u) * 2u, g_r = row0 + zidx;
  const bfloat4 z4 = bfloat4(0.0bf);
  sz[zidx][zj]      = g_r < a.rows ? ((const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK))[zj] : z4;
  sz[zidx][zj + 1u] = g_r < a.rows ? ((const device bfloat4*)(zeta + size_t(g_r) * INKLING_LOOP_RANK))[zj + 1u] : z4;
  #pragma unroll
  for (uint b = 0u; b < 3u; ++b) {
    const uint lin = b * 512u + t, fr = lin >> 4, fj = lin & 15u, fsw = fr & 15u;
    sf[fr][fj ^ fsw]   = ((const device bfloat4*)(forget + size_t(d0 + fr) * INKLING_LOOP_RANK))[fj];
    sg_w[fr][fj ^ fsw] = ((const device bfloat4*)(gain + size_t(d0 + fr) * INKLING_LOOP_RANK))[fj];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint dl = t & 31u, dsw = dl & 15u, rl0 = (t >> 5) * 4u;
  if (row0 + rl0 >= a.rows) return;
  float4 fd0 = 0.0f, gd0 = 0.0f, fd1 = 0.0f, gd1 = 0.0f, fd2 = 0.0f, gd2 = 0.0f;
  for (uint j = 0u; j < 16u; ++j) {
    const uint js = j ^ dsw;
    const float4 fv0 = float4(sf[dl][js]), gv0 = float4(sg_w[dl][js]);
    const float4 fv1 = float4(sf[dl + 32u][js]), gv1 = float4(sg_w[dl + 32u][js]);
    const float4 fv2 = float4(sf[dl + 64u][js]), gv2 = float4(sg_w[dl + 64u][js]);
    const float4 z0 = float4(sz[rl0][j]), z1 = float4(sz[rl0 + 1u][j]), z2 = float4(sz[rl0 + 2u][j]), z3 = float4(sz[rl0 + 3u][j]);
    const float4 zx = float4(z0.x, z1.x, z2.x, z3.x), zy = float4(z0.y, z1.y, z2.y, z3.y);
    const float4 zz = float4(z0.z, z1.z, z2.z, z3.z), zw = float4(z0.w, z1.w, z2.w, z3.w);
    fd0 = fma(fv0.w, zw, fma(fv0.z, zz, fma(fv0.y, zy, fma(fv0.x, zx, fd0))));
    gd0 = fma(gv0.w, zw, fma(gv0.z, zz, fma(gv0.y, zy, fma(gv0.x, zx, gd0))));
    fd1 = fma(fv1.w, zw, fma(fv1.z, zz, fma(fv1.y, zy, fma(fv1.x, zx, fd1))));
    gd1 = fma(gv1.w, zw, fma(gv1.z, zz, fma(gv1.y, zy, fma(gv1.x, zx, gd1))));
    fd2 = fma(fv2.w, zw, fma(fv2.z, zz, fma(fv2.y, zy, fma(fv2.x, zx, fd2))));
    gd2 = fma(gv2.w, zw, fma(gv2.z, zz, fma(gv2.y, zy, fma(gv2.x, zx, gd2))));
  }
  const uint dA = d0 + dl, dB = d0 + dl + 32u, dC = d0 + dl + 64u, r0 = row0 + rl0;
  for (uint i = 0u; i < 4u; ++i) {
    const uint gr = r0 + i;
    if (gr < a.rows) {
      const size_t ho = size_t(gr) * INKLING_LOOP_H;
      float mA, mB, mC;
      if (OTF) {
        const float2 mw = msg_w[size_t(gr) * INKLING_LOOP_MESSAGES + a.stride + role];
        const float iv0 = inv[size_t(gr) * 2u], iv1 = inv[size_t(gr) * 2u + 1u];
        mA = mw.x * (float(bank0[ho + dA]) * iv0) + mw.y * (float(bank1[ho + dA]) * iv1);
        mB = mw.x * (float(bank0[ho + dB]) * iv0) + mw.y * (float(bank1[ho + dB]) * iv1);
        mC = mw.x * (float(bank0[ho + dC]) * iv0) + mw.y * (float(bank1[ho + dC]) * iv1);
      } else {
        const size_t mo = size_t(gr) * a.stride;
        mA = m[mo + dA]; mB = m[mo + dB]; mC = m[mo + dC];
      }
      out[ho + dA] = inkling2_loop_blend_step4(fd0[i], gd0[i], h[ho + dA], mA);
      out[ho + dB] = inkling2_loop_blend_step4(fd1[i], gd1[i], h[ho + dB], mB);
      out[ho + dC] = inkling2_loop_blend_step4(fd2[i], gd2[i], h[ho + dC], mC);
    }
  }
}
[[max_total_threads_per_threadgroup(512)]] kernel void tf_inkling2_loop_blend_64x96(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]], const device float* h2 [[buffer(2)]],
    const device float* m0 [[buffer(3)]], const device float* m1 [[buffer(4)]], const device float* m2 [[buffer(5)]],
    const device bfloat* zeta [[buffer(6)]], const device bfloat* forget0 [[buffer(7)]], const device bfloat* forget1 [[buffer(8)]],
    const device bfloat* forget2 [[buffer(9)]], const device bfloat* gain0 [[buffer(10)]], const device bfloat* gain1 [[buffer(11)]],
    const device bfloat* gain2 [[buffer(12)]], device float* out0 [[buffer(13)]], device float* out1 [[buffer(14)]],
    device float* out2 [[buffer(15)]], constant InkLoopArgs& a [[buffer(16)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 sz[64][16], sf[96][16], sg_w[96][16];
  const uint d0 = tg.x * 96u, row0 = tg.y * 64u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  inkling2_loop_blend_64x96_impl<false>(role == 0u ? h0 : (role == 1u ? h1 : h2), role == 0u ? m0 : (role == 1u ? m1 : m2),
      nullptr, nullptr, nullptr, nullptr, zeta + size_t(role) * a.scratch_stride,
      role == 0u ? forget0 : (role == 1u ? forget1 : forget2), role == 0u ? gain0 : (role == 1u ? gain1 : gain2),
      role == 0u ? out0 : (role == 1u ? out1 : out2), sz, sf, sg_w, a, d0, row0, role, t);
}
[[max_total_threads_per_threadgroup(512)]] kernel void tf_inkling2_loop_blend_64x96_otf(
    const device float* h0 [[buffer(0)]], const device float* h1 [[buffer(1)]], const device float* h2 [[buffer(2)]],
    const device bfloat* bank0 [[buffer(3)]], const device bfloat* bank1 [[buffer(4)]], const device float* inv [[buffer(5)]],
    const device float2* msg_w [[buffer(6)]], const device bfloat* zeta [[buffer(7)]], const device bfloat* forget0 [[buffer(8)]],
    const device bfloat* forget1 [[buffer(9)]], const device bfloat* forget2 [[buffer(10)]], const device bfloat* gain0 [[buffer(11)]],
    const device bfloat* gain1 [[buffer(12)]], const device bfloat* gain2 [[buffer(13)]], device float* out0 [[buffer(14)]],
    device float* out1 [[buffer(15)]], device float* out2 [[buffer(16)]], constant InkLoopArgs& a [[buffer(17)]],
    uint3 tg [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]) {
  threadgroup bfloat4 sz[64][16], sf[96][16], sg_w[96][16];
  const uint d0 = tg.x * 96u, row0 = tg.y * 64u, role = tg.z;
  if (d0 >= INKLING_LOOP_H || row0 >= a.rows || role >= a.roles) return;
  inkling2_loop_blend_64x96_impl<true>(role == 0u ? h0 : (role == 1u ? h1 : h2), nullptr, bank0, bank1, inv, msg_w,
      zeta + size_t(role) * a.scratch_stride, role == 0u ? forget0 : (role == 1u ? forget1 : forget2),
      role == 0u ? gain0 : (role == 1u ? gain1 : gain2), role == 0u ? out0 : (role == 1u ? out1 : out2), sz, sf, sg_w, a, d0, row0, role, t);
}
