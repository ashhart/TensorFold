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
