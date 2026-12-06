// Fast R=2..6 (128t/256t, 8 or 16 outs/TG) spill-free GEMV w/ fused-X Q=2 reuse & optional peer BF16 pack.
template <uint R, uint Q, bool PACK, uint SGS>
inline void tf_dense_tg_impl(const device float* X, const device uchar* W, TfDenseJob j, uint block,
                             constant TfDenseRows& a, device uchar* Y, uint4 pack, device uint* send_base,
                             uint sg, uint lane, uint tid, threadgroup float* xs) {
  constexpr uint TH = SGS * 32u, OUTS_TG = Q * SGS;
  const uint rows = min(a.rows, R), o0 = OUTS_TG * block + Q * sg;
  const bool active0 = o0 < j.outs, active1 = (Q == 2u) && ((o0 + 1u) < j.outs);
  float a0[R], a1[R];
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) a0[r] = 0.0f, a1[r] = 0.0f;
  if ((j.in0 & 127u) == 0u && (j.in_total & 15u) == 0u && (j.w & 15ul) == 0ul && (j.x_col & 3u) == 0u &&
      (a.x_stride & 3u) == 0u && (j.ins % 512u) == 0u &&
      (j.format == TF_FP8_BLOCK || j.format == TF_BF16 || j.format == TF_FP32)) {
    const device float4* X4 = reinterpret_cast<const device float4*>(X + j.x_col);
    const ulong x_s4 = ulong(a.x_stride >> 2);
    if (j.format == TF_FP8_BLOCK) {
      threadgroup float4* xf4 = reinterpret_cast<threadgroup float4*>(xs);
      const uint c512 = j.ins / 512u, sb_cols = (j.in_total + 127u) / 128u, sub_sb = lane >> 3;
      const device float* S = reinterpret_cast<const device float*>(W + j.s);
      const uint og0 = j.out0 + o0;
      const ulong row0 = j.w + ulong(og0) * j.in_total + j.in0, row1 = row0 + j.in_total;
      const ulong sc0 = ulong(og0 >> 7) * sb_cols + (j.in0 >> 7), sc1 = ulong((og0 + 1u) >> 7) * sb_cols + (j.in0 >> 7);
      for (uint c = 0u; c < c512; ++c) {
        for (uint idx = tid; idx < R * 128u; idx += TH) {
          const uint rr = idx >> 7, col4 = idx & 127u;
          xf4[idx] = (rr < rows) ? X4[ulong(rr) * x_s4 + c * 128u + col4] : float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (active0) {
          const uint sb = c * 4u + sub_sb;
          const float s0 = S[sc0 + sb] * 256.0f;
          const uint4 q0 = *reinterpret_cast<const device uint4*>(W + row0 + c * 512u + lane * 16u);
          const float4 w00 = tf_fp8x4(q0.x), w01 = tf_fp8x4(q0.y), w02 = tf_fp8x4(q0.z), w03 = tf_fp8x4(q0.w);
          const float s1 = active1 ? ((sc1 == sc0) ? s0 : (S[sc1 + sb] * 256.0f)) : 0.0f;
          const uint4 q1 = active1 ? *reinterpret_cast<const device uint4*>(W + row1 + c * 512u + lane * 16u) : uint4(0u);
          const float4 w10 = tf_fp8x4(q1.x), w11 = tf_fp8x4(q1.y), w12 = tf_fp8x4(q1.z), w13 = tf_fp8x4(q1.w);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < R; ++r) {
            const uint xb = r * 128u + lane * 4u;
            const float4 x0 = xf4[xb], x1 = xf4[xb + 1u], x2 = xf4[xb + 2u], x3 = xf4[xb + 3u];
            a0[r] = fma(dot(w00, x0) + dot(w01, x1) + dot(w02, x2) + dot(w03, x3), s0, a0[r]);
            if (active1) a1[r] = fma(dot(w10, x0) + dot(w11, x1) + dot(w12, x2) + dot(w13, x3), s1, a1[r]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    } else if (j.format == TF_BF16) {
      if (active0) {
        const ulong r0 = j.w + 2ul * (ulong(j.out0 + o0) * j.in_total + j.in0);
        const ulong r1 = r0 + 2ul * j.in_total;
        for (uint c = 0u; c < j.ins / 256u; ++c) {
          const uint off = 2u * (c * 256u + lane * 8u), xo = c * 64u + lane * 2u;
          const uint4 q0 = *reinterpret_cast<const device uint4*>(W + r0 + off);
          const float4 w00 = tf_bf16x4(q0.x, q0.y), w01 = tf_bf16x4(q0.z, q0.w);
          const uint4 q1 = active1 ? *reinterpret_cast<const device uint4*>(W + r1 + off) : uint4(0u);
          const float4 w10 = tf_bf16x4(q1.x, q1.y), w11 = tf_bf16x4(q1.z, q1.w);
          #pragma clang loop unroll(full)
          for (uint r = 0u; r < R; ++r) {
            const ulong rx = ulong(min(r, rows - 1u)) * x_s4 + xo;
            const float4 x0 = X4[rx], x1 = X4[rx + 1u];
            a0[r] += dot(w00, x0) + dot(w01, x1);
            if (active1) a1[r] += dot(w10, x0) + dot(w11, x1);
          }
        }
      }
    } else if (active0) {
      const ulong in_s4 = ulong(j.in_total >> 2), in0_4 = ulong(j.in0 >> 2);
      const device float4* W4 = reinterpret_cast<const device float4*>(W + j.w);
      for (uint c = 0u; c < j.ins / 128u; ++c) {
        const uint xo = c * 32u + lane;
        const float4 w0 = W4[ulong(j.out0 + o0) * in_s4 + in0_4 + xo];
        const float4 w1 = active1 ? W4[ulong(j.out0 + o0 + 1u) * in_s4 + in0_4 + xo] : float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = X4[ulong(min(r, rows - 1u)) * x_s4 + xo];
          a0[r] += dot(w0, xv);
          if (active1) a1[r] += dot(w1, xv);
        }
      }
    }
  } else {
    for (uint c = 0u; c < j.ins / 128u; ++c) {
      for (uint i = tid; i < R * 128u; i += TH)
        xs[i] = i / 128u < rows ? X[ulong(i / 128u) * a.x_stride + j.x_col + 128u * c + i % 128u] : 0.0f;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (active0) {
        float w0[4]; tf_dense_weights(W, j, j.out0 + o0, c, lane, w0);
        float w1[4]; if (active1) tf_dense_weights(W, j, j.out0 + o0 + 1u, c, lane, w1);
        #pragma clang loop unroll(full)
        for (uint r = 0u; r < R; ++r) {
          const float4 x = *reinterpret_cast<const threadgroup float4*>(xs + r * 128u + 4u * lane);
          a0[r] = fma(w0[3], x.w, fma(w0[2], x.z, fma(w0[1], x.y, fma(w0[0], x.x, a0[r]))));
          if (active1) a1[r] = fma(w1[3], x.w, fma(w1[2], x.z, fma(w1[1], x.y, fma(w1[0], x.x, a1[r]))));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  const ulong st_u1 = ulong(pack.z) * 2ul;
  #pragma clang loop unroll(full)
  for (uint r = 0u; r < R; ++r) {
    if (r >= rows) continue;
    const float v0 = active0 ? tf_dense_lanes(a0[r]) : 0.0f;
    const float v1 = active1 ? tf_dense_lanes(a1[r]) : 0.0f;
    if (active0 && lane == 0u) {
      const ulong at0 = ulong(r) * a.y_stride + j.y_col + o0;
      if (a.y_f32) {
        reinterpret_cast<device float*>(Y)[at0] = v0;
        if (active1) reinterpret_cast<device float*>(Y)[at0 + 1u] = v1;
        if (PACK && Q == 2u && pack.y > 1u && active1) {
          const uint pk = tf_bf16x2(v0, v1);
          for (uint p = 0u; p < pack.y; ++p) if (p != pack.x) send_base[ulong(p) * st_u1 + (at0 >> 1)] = pk;
        }
      } else {
        reinterpret_cast<device bfloat*>(Y)[at0] = bfloat(v0);
        if (active1) reinterpret_cast<device bfloat*>(Y)[at0 + 1u] = bfloat(v1);
      }
    }
  }
}

#define TF_EXLR8_TG(R, Q, SGS, NAME)                                                                                     \
  kernel void NAME(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],                             \
                   const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],                \
                   constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                  \
                   uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {                  \
    threadgroup float xs[R * 512];                                                                                       \
    const uint2 at = groups[g];                                                                                          \
    tf_dense_tg_impl<R, Q, false, SGS>(X, W, jobs[at.x], at.y, a, Y, uint4(0u), nullptr, sg, lane, tid, xs);             \
  }
TF_EXLR8_TG(2, 2, 8, tf_exlr8_dense_tg2_2)
TF_EXLR8_TG(3, 2, 8, tf_exlr8_dense_tg2_3)
TF_EXLR8_TG(4, 1, 8, tf_exlr8_dense_tg2_4)
TF_EXLR8_TG(5, 1, 8, tf_exlr8_dense_tg2_5)
TF_EXLR8_TG(6, 1, 8, tf_exlr8_dense_tg2_6)
TF_EXLR8_TG(4, 2, 8, tf_exlr8_dense_tg2_q2_4)
TF_EXLR8_TG(5, 2, 8, tf_exlr8_dense_tg2_q2_5)
TF_EXLR8_TG(6, 2, 8, tf_exlr8_dense_tg2_q2_6)

#define TF_EXLR8_PACK(R, Q, SGS, NAME)                                                                                   \
  kernel void NAME(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],                             \
                   const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],                \
                   constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],                                 \
                   constant uint4& pack [[buffer(6)]], device uint* send_base [[buffer(7)]],                             \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                  \
                   uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {                  \
    threadgroup float xs[R * 512];                                                                                       \
    const uint2 at = groups[g];                                                                                          \
    tf_dense_tg_impl<R, Q, true, SGS>(X, W, jobs[at.x], at.y, a, Y, pack, send_base, sg, lane, tid, xs);                 \
  }
TF_EXLR8_PACK(2, 2, 8, tf_exlr8_dense_pack_bf16_2)
TF_EXLR8_PACK(3, 2, 8, tf_exlr8_dense_pack_bf16_3)
TF_EXLR8_PACK(4, 2, 8, tf_exlr8_dense_pack_bf16_4)
TF_EXLR8_PACK(5, 2, 8, tf_exlr8_dense_pack_bf16_5)
TF_EXLR8_PACK(6, 2, 8, tf_exlr8_dense_pack_bf16_6)

// Fast R=1 Q=4 (128t, 16 outs/TG via groups16) zero-barrier direct-X FP8 GEMV w/ float4 Y + uint2 peer BF16 pack!
kernel void tf_exlr8_dense_1_pack_bf16(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                       const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                       constant TfDenseRows& a [[buffer(4)]], device float* Y [[buffer(5)]],
                                       constant uint4& pack [[buffer(6)]], device uint2* send_base [[buffer(7)]],
                                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                       uint g [[threadgroup_position_in_grid]]) {
  (void)a;
  const uint2 at = groups[g];
  const TfDenseJob j = jobs[at.x];
  const uint o0 = 16u * at.y + 4u * sg;
  if (o0 >= j.outs) return;
  const bool full4 = (o0 + 3u) < j.outs;
  const device float4* X4 = reinterpret_cast<const device float4*>(X + j.x_col);
  const uint c512 = j.ins / 512u, sb_cols = (j.in_total + 127u) / 128u, sub_sb = lane >> 3;
  const device float* S = reinterpret_cast<const device float*>(W + j.s);
  const uint og0 = j.out0 + o0;
  const ulong row0 = j.w + ulong(og0) * j.in_total + j.in0;
  const ulong sc0 = ulong(og0 >> 7) * sb_cols + (j.in0 >> 7);
  const ulong sc3 = ulong((og0 + 3u) >> 7) * sb_cols + (j.in0 >> 7);
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (uint c = 0u; c < c512; ++c) {
    const uint xo = c * 128u + lane * 4u, sb = c * 4u + sub_sb;
    const float4 x0 = X4[xo], x1 = X4[xo + 1u], x2 = X4[xo + 2u], x3 = X4[xo + 3u];
    const float s0 = S[sc0 + sb] * 256.0f;
    const uint4 q0 = *reinterpret_cast<const device uint4*>(W + row0 + c * 512u + lane * 16u);
    acc0 = fma(dot(tf_fp8x4(q0.x), x0) + dot(tf_fp8x4(q0.y), x1) +
               dot(tf_fp8x4(q0.z), x2) + dot(tf_fp8x4(q0.w), x3), s0, acc0);
    if (full4) {
      const float s1 = (sc3 == sc0) ? s0 : (S[ulong((og0 + 1u) >> 7) * sb_cols + (j.in0 >> 7) + sb] * 256.0f);
      const float s2 = (sc3 == sc0) ? s0 : (S[ulong((og0 + 2u) >> 7) * sb_cols + (j.in0 >> 7) + sb] * 256.0f);
      const float s3 = (sc3 == sc0) ? s0 : (S[sc3 + sb] * 256.0f);
      const uint4 q1 = *reinterpret_cast<const device uint4*>(W + row0 + j.in_total + c * 512u + lane * 16u);
      const uint4 q2 = *reinterpret_cast<const device uint4*>(W + row0 + 2ul * j.in_total + c * 512u + lane * 16u);
      const uint4 q3 = *reinterpret_cast<const device uint4*>(W + row0 + 3ul * j.in_total + c * 512u + lane * 16u);
      acc1 = fma(dot(tf_fp8x4(q1.x), x0) + dot(tf_fp8x4(q1.y), x1) +
                 dot(tf_fp8x4(q1.z), x2) + dot(tf_fp8x4(q1.w), x3), s1, acc1);
      acc2 = fma(dot(tf_fp8x4(q2.x), x0) + dot(tf_fp8x4(q2.y), x1) +
                 dot(tf_fp8x4(q2.z), x2) + dot(tf_fp8x4(q2.w), x3), s2, acc2);
      acc3 = fma(dot(tf_fp8x4(q3.x), x0) + dot(tf_fp8x4(q3.y), x1) +
                 dot(tf_fp8x4(q3.z), x2) + dot(tf_fp8x4(q3.w), x3), s3, acc3);
    }
  }
  const float v0 = tf_dense_lanes(acc0), v1 = tf_dense_lanes(acc1), v2 = tf_dense_lanes(acc2), v3 = tf_dense_lanes(acc3);
  if (lane != 0u) return;
  const ulong at0 = ulong(j.y_col + o0);
  if (full4) {
    *reinterpret_cast<device float4*>(Y + at0) = float4(v0, v1, v2, v3);
    if (pack.y > 1u) {
      const uint2 pk = uint2(tf_bf16x2(v0, v1), tf_bf16x2(v2, v3));
      const ulong idx2 = at0 >> 2;
      for (uint p = 0u; p < pack.y; ++p) if (p != pack.x) send_base[ulong(p) * pack.z + idx2] = pk;
    }
  } else {
    Y[at0] = v0;
    if ((o0 + 1u) < j.outs) Y[at0 + 1u] = v1;
    if ((o0 + 2u) < j.outs) Y[at0 + 2u] = v2;
  }
}
