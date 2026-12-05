// M5 NAX prompt dense kernel: 4 simdgroups cover 64 rows x 32 outputs with SK=1 and shared L1 weight reads.
[[kernel, max_total_threads_per_threadgroup(128)]] void glm_dense_m5_prompt(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint2 at = groups[tg.x];
  const TfDenseJob j = jobs[at.x];
  const uint o0 = 32u * at.y;
  const uint row0 = tg.y * 64u + sg * 16u;
  if (o0 >= j.outs || row0 >= a.rows) return;
  const uint steps = j.ins >> 4;
  if (steps == 0u) return;

  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint in_blocks = (j.in_total + 127u) / 128u;
  const uint rows = a.rows;

  const uint ro0 = o0 + hy;
  const uint ro1 = o0 + hy + 8u;
  const uint ro2 = o0 + 16u + hy;
  const uint ro3 = o0 + 16u + hy + 8u;
  const bool v0 = ro0 < j.outs;
  const bool v1 = ro1 < j.outs;
  const bool v2 = ro2 < j.outs;
  const bool v3 = ro3 < j.outs;

  const uint r0 = row0 + hy;
  const uint r1 = row0 + hy + 8u;
  const bool live_x0 = r0 < rows;
  const bool live_x1 = r1 < rows;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, true,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const device float* xp0 = X + ulong(r0) * a.x_stride + j.x_col + hx;
  const device float* xp1 = X + ulong(r1) * a.x_stride + j.x_col + hx;

  if (j.format == GLM_D_INT4_TILE) {
    const uint k_tiles = j.in_total >> 5;
    const uint idx = (hy << 2) | (hx >> 2);
    const device uint* wp = reinterpret_cast<const device uint*>(W + j.w) + ulong(at.y) * k_tiles * 128u + idx;
    const device half* sp = reinterpret_cast<const device half*>(W + j.s) + ulong(at.y) * k_tiles * 32u + hy;
    for (uint kt = 0u; kt < k_tiles; ++kt, wp += 128u, sp += 32u) {
      const uint q0 = wp[0], q1 = wp[32], q2 = wp[64], q3 = wp[96];
      const half s0 = sp[0], s1 = sp[8], s2 = sp[16], s3 = sp[24];
      const uint off0 = 32u * kt;
      {
        const bfloat4 w0 = glm_int4_4_bf(q0, s0);
        const bfloat4 w1 = glm_int4_4_bf(q1, s1);
        const bfloat4 w2 = glm_int4_4_bf(q2, s2);
        const bfloat4 w3 = glm_int4_4_bf(q3, s3);
        right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
        right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
        right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
        right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
        if (live_x0) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off0);
          left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
        } else {
          left[0] = bfloat(0.0f); left[1] = bfloat(0.0f); left[2] = bfloat(0.0f); left[3] = bfloat(0.0f);
        }
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off0);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
        op.run(left, right, acc);
      }
      {
        const bfloat4 w0 = glm_int4_4_bf(q0 >> 16, s0);
        const bfloat4 w1 = glm_int4_4_bf(q1 >> 16, s1);
        const bfloat4 w2 = glm_int4_4_bf(q2 >> 16, s2);
        const bfloat4 w3 = glm_int4_4_bf(q3 >> 16, s3);
        right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
        right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
        right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
        right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
        const uint off1 = off0 + 16u;
        if (live_x0) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off1);
          left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
        } else {
          left[0] = bfloat(0.0f); left[1] = bfloat(0.0f); left[2] = bfloat(0.0f); left[3] = bfloat(0.0f);
        }
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off1);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
        op.run(left, right, acc);
      }
    }
  } else if (j.format == GLM_D_FP8_TILE) {
    const uint k_tiles = j.in_total >> 4;
    const uint idx = (hy << 2) | (hx >> 2);
    const device uint* wp = reinterpret_cast<const device uint*>(W + j.w) + ulong(at.y) * k_tiles * 128u + idx;
    for (uint b = 0u; b < steps; ++b, wp += 128u) {
      const bfloat4 w0 = glm_e4m3_4_raw(wp[0]);
      const bfloat4 w1 = glm_e4m3_4_raw(wp[32]);
      const bfloat4 w2 = glm_e4m3_4_raw(wp[64]);
      const bfloat4 w3 = glm_e4m3_4_raw(wp[96]);
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      const uint off = 16u * b;
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      } else {
        left[0] = bfloat(0.0f); left[1] = bfloat(0.0f); left[2] = bfloat(0.0f); left[3] = bfloat(0.0f);
      }
      if (live_x1) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
        left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
      } else {
        left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
      }
      op.run(left, right, acc);
    }
  } else if (j.format == GLM_D_BF16) {
    const device bfloat* wp0 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro0) * j.in_total + j.in0 + hx;
    const device bfloat* wp1 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro1) * j.in_total + j.in0 + hx;
    const device bfloat* wp2 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro2) * j.in_total + j.in0 + hx;
    const device bfloat* wp3 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro3) * j.in_total + j.in0 + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = 0u; b < steps; ++b) {
      const uint off = 16u * b;
      const bfloat4 w0 = v0 ? *reinterpret_cast<const device bfloat4*>(wp0 + off) : z;
      const bfloat4 w1 = v1 ? *reinterpret_cast<const device bfloat4*>(wp1 + off) : z;
      const bfloat4 w2 = v2 ? *reinterpret_cast<const device bfloat4*>(wp2 + off) : z;
      const bfloat4 w3 = v3 ? *reinterpret_cast<const device bfloat4*>(wp3 + off) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      } else {
        left[0] = bfloat(0.0f); left[1] = bfloat(0.0f); left[2] = bfloat(0.0f); left[3] = bfloat(0.0f);
      }
      if (live_x1) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
        left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
      } else {
        left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
      }
      op.run(left, right, acc);
    }
  } else {
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = 0u; b < steps; ++b) {
      const uint col = j.in0 + 16u * b + hx;
      const bfloat4 w0 = v0 ? glm_load_w4(W, j, j.out0 + ro0, col, in_blocks) : z;
      const bfloat4 w1 = v1 ? glm_load_w4(W, j, j.out0 + ro1, col, in_blocks) : z;
      const bfloat4 w2 = v2 ? glm_load_w4(W, j, j.out0 + ro2, col, in_blocks) : z;
      const bfloat4 w3 = v3 ? glm_load_w4(W, j, j.out0 + ro3, col, in_blocks) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      const uint off = 16u * b;
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      } else {
        left[0] = bfloat(0.0f); left[1] = bfloat(0.0f); left[2] = bfloat(0.0f); left[3] = bfloat(0.0f);
      }
      if (live_x1) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
        left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
      } else {
        left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
      }
      op.run(left, right, acc);
    }
  }

  if (live_x0) {
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      const uint c0 = o0 + hx + e;
      const uint c1 = o0 + 16u + hx + e;
      if (c0 < j.outs) {
        const float sum = acc[e] * glm_post_scale(W, j, j.out0 + c0);
        const ulong at_y = ulong(r0) * a.y_stride + j.y_col + c0;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
      if (c1 < j.outs) {
        const float sum = acc[8 + e] * glm_post_scale(W, j, j.out0 + c1);
        const ulong at_y = ulong(r0) * a.y_stride + j.y_col + c1;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
    }
  }
  if (live_x1) {
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      const uint c0 = o0 + hx + e;
      const uint c1 = o0 + 16u + hx + e;
      if (c0 < j.outs) {
        const float sum = acc[4 + e] * glm_post_scale(W, j, j.out0 + c0);
        const ulong at_y = ulong(r1) * a.y_stride + j.y_col + c0;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
      if (c1 < j.outs) {
        const float sum = acc[12 + e] * glm_post_scale(W, j, j.out0 + c1);
        const ulong at_y = ulong(r1) * a.y_stride + j.y_col + c1;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
    }
  }
}
