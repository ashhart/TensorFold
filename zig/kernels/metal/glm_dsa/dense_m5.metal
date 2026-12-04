// M5 NAX split-K=8 dense projection kernels for GLM-5.3 (rows 1, 2..8, 9..16) over EXLR8 TfDenseJob tables.
// Supports TF_BF16 (6), TF_FP8_ROW (5), TF_FP8_BLOCK (4), TF_INT4 (2). Compiled through frags.source() (inlines nax.h).
#include "../nax.h"
#pragma METAL fp contract(off)
using namespace metal;

constant constexpr uint GLM_D_INT4 = 2u, GLM_D_FP8_BLOCK = 4u, GLM_D_FP8_ROW = 5u, GLM_D_BF16 = 6u, GLM_D_INT4_TILE = 14u, GLM_D_FP8_TILE = 15u;

struct TfDenseJob {
  uint format, out0, outs, in0;
  uint ins, out_total, in_total, x_col;
  uint y_col, pad0, pad1, pad2;
  ulong w, s;
};

struct TfDenseRows {
  uint rows, x_stride, y_stride, y_f32;
};

// SWAR E4M3 -> half4 scaled by 2^-8 (2 uint32 bit-ops for 4 bytes, zero branches/multiplies; scale * 256.0f applied once after K-loop).
inline half4 glm_e4m3_4_half(uint q) {
  const uint lo = ((q & 0x007F007Fu) << 7) | ((q & 0x00800080u) << 8);
  const uint q8 = q >> 8;
  const uint hi = ((q8 & 0x007F007Fu) << 7) | ((q8 & 0x00800080u) << 8);
  const half2 p0 = as_type<half2>(lo);
  const half2 p1 = as_type<half2>(hi);
  return half4(p0.x, p1.x, p0.y, p1.y);
}

inline bfloat4 glm_e4m3_4_raw(uint q) {
  return bfloat4(glm_e4m3_4_half(q));
}

// SWAR INT4 g32 -> bfloat4: (1024 + n) - 1032 is bit-exact in fp16 for n in [0..15], then * scale in fp16.
inline bfloat4 glm_int4_4_bf(uint q16, half s) {
  const half2 sc = half2(s);
  const half2 off = half2(1032.0h);
  const half2 h0 = as_type<half2>((0x6400u | (q16 & 0xFu)) | ((0x6400u | ((q16 >> 4) & 0xFu)) << 16));
  const half2 h1 = as_type<half2>((0x6400u | ((q16 >> 8) & 0xFu)) | ((0x6400u | ((q16 >> 12) & 0xFu)) << 16));
  return bfloat4(half4((h0 - off) * sc, (h1 - off) * sc));
}

inline bfloat4 glm_load_w4(const device uchar* W, TfDenseJob j, uint o, uint col, uint in_blocks) {
  if (j.format == GLM_D_FP8_ROW) {
    const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + col);
    return glm_e4m3_4_raw(q);
  }
  if (j.format == GLM_D_BF16) {
    return *reinterpret_cast<const device bfloat4*>(W + j.w + 2ul * (ulong(o) * j.in_total + col));
  }
  if (j.format == GLM_D_FP8_BLOCK) {
    const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + col);
    const float sc = reinterpret_cast<const device float*>(W + j.s)[ulong(o / 128u) * in_blocks + col / 128u] * 256.0f;
    const float4 v = float4(glm_e4m3_4_raw(q)) * sc;
    return bfloat4(v);
  }
  // TF_INT4 (g32, signed [-8, 7] * f16 scale)
  const ushort q = *reinterpret_cast<const device ushort*>(W + j.w + ulong(o) * (j.in_total / 2u) + col / 2u);
  const float sc = float(*reinterpret_cast<const device half*>(W + j.s + 2ul * (ulong(o) * (j.in_total / 32u) + col / 32u)));
  return bfloat4(
      bfloat(float(int(q & 15u) - 8) * sc),
      bfloat(float(int((q >> 4) & 15u) - 8) * sc),
      bfloat(float(int((q >> 8) & 15u) - 8) * sc),
      bfloat(float(int((q >> 12) & 15u) - 8) * sc));
}

inline float glm_post_scale(const device uchar* W, TfDenseJob j, uint o) {
  if (j.format == GLM_D_FP8_ROW || j.format == GLM_D_FP8_TILE) {
    return reinterpret_cast<const device float*>(W + j.s)[o] * 256.0f;
  }
  return 1.0f;
}

template <uint MODE>
inline void glm_dense_m5_impl(
    const device float* X, const device uchar* W,
    const device TfDenseJob* jobs, const device uint2* groups,
    constant TfDenseRows& a, device uchar* Y,
    uint g, uint sg, uint lane, threadgroup float* part) {
  const uint2 at = groups[g];
  const TfDenseJob j = jobs[at.x];
  const uint o0 = 32u * at.y;
  if (o0 >= j.outs) return;
  const uint steps = j.ins / 128u;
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

  if (MODE == 0u) {
    // 1 row: only hy == 0 holds live left elements.
    TF_UNROLL
    for (short e = 0; e < 8; ++e) left[e] = bfloat(0.0f);
  } else if (MODE == 1u) {
    // 2..8 rows: upper half of left (rows 8..15) is always zero.
    left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
  }

  const bool live_x0 = (MODE == 0u) ? (hy == 0u) : (hy < rows);
  const bool live_x1 = (MODE == 2u) && ((hy + 8u) < rows);
  const uint k_start = sg * steps;
  const uint k_end = k_start + steps;

  if (j.format == GLM_D_FP8_ROW) {
    const device uchar* wp0 = W + j.w + ulong(j.out0 + ro0) * j.in_total + j.in0 + hx;
    const device uchar* wp1 = W + j.w + ulong(j.out0 + ro1) * j.in_total + j.in0 + hx;
    const device uchar* wp2 = W + j.w + ulong(j.out0 + ro2) * j.in_total + j.in0 + hx;
    const device uchar* wp3 = W + j.w + ulong(j.out0 + ro3) * j.in_total + j.in0 + hx;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = k_start; b < k_end; ++b) {
      const uint off = 16u * b;
      const bfloat4 w0 = v0 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp0 + off)) : z;
      const bfloat4 w1 = v1 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp1 + off)) : z;
      const bfloat4 w2 = v2 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp2 + off)) : z;
      const bfloat4 w3 = v3 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp3 + off)) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  } else if (j.format == GLM_D_BF16) {
    const device bfloat* wp0 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro0) * j.in_total + j.in0 + hx;
    const device bfloat* wp1 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro1) * j.in_total + j.in0 + hx;
    const device bfloat* wp2 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro2) * j.in_total + j.in0 + hx;
    const device bfloat* wp3 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro3) * j.in_total + j.in0 + hx;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = k_start; b < k_end; ++b) {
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
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  } else {
    for (uint b = k_start; b < k_end; ++b) {
      const uint col = j.in0 + 16u * b + hx;
      const bfloat4 z = bfloat4(bfloat(0.0f));
      const bfloat4 w0 = v0 ? glm_load_w4(W, j, j.out0 + ro0, col, in_blocks) : z;
      const bfloat4 w1 = v1 ? glm_load_w4(W, j, j.out0 + ro1, col, in_blocks) : z;
      const bfloat4 w2 = v2 ? glm_load_w4(W, j, j.out0 + ro2, col, in_blocks) : z;
      const bfloat4 w3 = v3 ? glm_load_w4(W, j, j.out0 + ro3, col, in_blocks) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];

      const uint xcol = j.x_col + 16u * b + hx;
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(X + ulong(hy) * a.x_stride + xcol);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(X + ulong(hy + 8u) * a.x_stride + xcol);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  }

  if (MODE == 0u) {
    // 1 row: 8 simdgroups x 32 outputs = 256 floats (1 KB TG).
    if (hy == 0u) {
      TF_UNROLL
      for (uint e = 0u; e < 4u; ++e) {
        part[sg * 32u + hx + e] = acc[e];
        part[sg * 32u + 16u + hx + e] = acc[8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint oo = o0 + lane;
      if (oo < j.outs) {
        float sum = part[lane];
        TF_UNROLL
        for (uint s = 1u; s < 8u; ++s) sum += part[s * 32u + lane];
        sum *= glm_post_scale(W, j, j.out0 + oo);
        const ulong at_y = j.y_col + oo;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
    }
    return;
  }

  // MODE 1 (2..8 rows) & MODE 2 (9..16 rows): reduce lower 8 rows first.
  const uint n_lo = min(8u, rows);
  if (hy < n_lo) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      part[base + e] = acc[e];
      part[base + 16u + e] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < n_lo) {
    const uint oo = o0 + lane;
    if (oo < j.outs) {
      float sum = part[sg * 32u + lane];
      TF_UNROLL
      for (uint s = 1u; s < 8u; ++s) sum += part[(s * 8u + sg) * 32u + lane];
      sum *= glm_post_scale(W, j, j.out0 + oo);
      const ulong at_y = ulong(sg) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
      else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
    }
  }
  if (MODE == 1u || rows <= 8u) return;

  const uint n_hi = rows - 8u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hy < n_hi) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      part[base + e] = acc[4 + e];
      part[base + 16u + e] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < n_hi) {
    const uint oo = o0 + lane;
    if (oo < j.outs) {
      float sum = part[sg * 32u + lane];
      TF_UNROLL
      for (uint s = 1u; s < 8u; ++s) sum += part[(s * 8u + sg) * 32u + lane];
      sum *= glm_post_scale(W, j, j.out0 + oo);
      const ulong at_y = ulong(8u + sg) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
      else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
    }
  }
}

template <uint MODE, uint SK>
inline void glm_dense_m5_sk(
    const device float* X, const device uchar* W,
    const device TfDenseJob* jobs, const device uint2* groups,
    constant TfDenseRows& a, device uchar* Y,
    uint g, uint sg, uint lane, threadgroup float* part) {
  const uint2 at = groups[g];
  const TfDenseJob j = jobs[at.x];
  const uint o0 = 32u * at.y;
  if (o0 >= j.outs) return;
  const uint steps = j.ins / (16u * SK);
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
  if (MODE == 0u) {
    TF_UNROLL
    for (short e = 0; e < 8; ++e) left[e] = bfloat(0.0f);
  } else if (MODE == 1u) {
    left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
  }

  const bool live_x0 = (MODE == 0u) ? (hy == 0u) : (hy < rows);
  const bool live_x1 = (MODE == 2u) && ((hy + 8u) < rows);
  const uint k_start = (SK == 1u) ? 0u : (sg * steps);
  const uint k_end = k_start + steps;

  if (j.format == GLM_D_INT4_TILE) {
    const uint kt_start = k_start >> 1;
    const uint kt_end = k_end >> 1;
    const uint k_tiles = j.in_total >> 5;
    const uint idx = (hy << 2) | (hx >> 2);
    const device uint* wp = reinterpret_cast<const device uint*>(W + j.w) + (ulong(at.y) * k_tiles + kt_start) * 128u + idx;
    const device half* sp = reinterpret_cast<const device half*>(W + j.s) + (ulong(at.y) * k_tiles + kt_start) * 32u + hy;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    for (uint kt = kt_start; kt < kt_end; ++kt, wp += 128u, sp += 32u) {
      const uint q0 = wp[0];
      const uint q1 = wp[32];
      const uint q2 = wp[64];
      const uint q3 = wp[96];
      const half s0 = sp[0];
      const half s1 = sp[8];
      const half s2 = sp[16];
      const half s3 = sp[24];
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
        }
        if (MODE == 2u) {
          if (live_x1) {
            const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off0);
            left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
          } else {
            left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
          }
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
        }
        if (MODE == 2u) {
          if (live_x1) {
            const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off1);
            left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
          } else {
            left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
          }
        }
        op.run(left, right, acc);
      }
    }
  } else if (j.format == GLM_D_FP8_TILE) {
    const uint k_tiles = j.in_total >> 4;
    const uint idx = (hy << 2) | (hx >> 2);
    const device uint* wp = reinterpret_cast<const device uint*>(W + j.w) + (ulong(at.y) * k_tiles + k_start) * 128u + idx;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    for (uint b = k_start; b < k_end; ++b, wp += 128u) {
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
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  } else if (j.format == GLM_D_FP8_ROW) {
    const device uchar* wp0 = W + j.w + ulong(j.out0 + ro0) * j.in_total + j.in0 + hx;
    const device uchar* wp1 = W + j.w + ulong(j.out0 + ro1) * j.in_total + j.in0 + hx;
    const device uchar* wp2 = W + j.w + ulong(j.out0 + ro2) * j.in_total + j.in0 + hx;
    const device uchar* wp3 = W + j.w + ulong(j.out0 + ro3) * j.in_total + j.in0 + hx;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = k_start; b < k_end; ++b) {
      const uint off = 16u * b;
      const bfloat4 w0 = v0 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp0 + off)) : z;
      const bfloat4 w1 = v1 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp1 + off)) : z;
      const bfloat4 w2 = v2 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp2 + off)) : z;
      const bfloat4 w3 = v3 ? glm_e4m3_4_raw(*reinterpret_cast<const device uint*>(wp3 + off)) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(xp0 + off);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  } else if (j.format == GLM_D_BF16) {
    const device bfloat* wp0 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro0) * j.in_total + j.in0 + hx;
    const device bfloat* wp1 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro1) * j.in_total + j.in0 + hx;
    const device bfloat* wp2 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro2) * j.in_total + j.in0 + hx;
    const device bfloat* wp3 = reinterpret_cast<const device bfloat*>(W + j.w) + ulong(j.out0 + ro3) * j.in_total + j.in0 + hx;
    const device float* xp0 = X + ulong(hy) * a.x_stride + j.x_col + hx;
    const device float* xp1 = X + ulong(hy + 8u) * a.x_stride + j.x_col + hx;
    const bfloat4 z = bfloat4(bfloat(0.0f));
    for (uint b = k_start; b < k_end; ++b) {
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
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(xp1 + off);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  } else {
    for (uint b = k_start; b < k_end; ++b) {
      const uint col = j.in0 + 16u * b + hx;
      const bfloat4 z = bfloat4(bfloat(0.0f));
      const bfloat4 w0 = v0 ? glm_load_w4(W, j, j.out0 + ro0, col, in_blocks) : z;
      const bfloat4 w1 = v1 ? glm_load_w4(W, j, j.out0 + ro1, col, in_blocks) : z;
      const bfloat4 w2 = v2 ? glm_load_w4(W, j, j.out0 + ro2, col, in_blocks) : z;
      const bfloat4 w3 = v3 ? glm_load_w4(W, j, j.out0 + ro3, col, in_blocks) : z;
      right[0] = w0[0]; right[1] = w0[1]; right[2] = w0[2]; right[3] = w0[3];
      right[4] = w1[0]; right[5] = w1[1]; right[6] = w1[2]; right[7] = w1[3];
      right[8] = w2[0]; right[9] = w2[1]; right[10] = w2[2]; right[11] = w2[3];
      right[12] = w3[0]; right[13] = w3[1]; right[14] = w3[2]; right[15] = w3[3];
      const uint xcol = j.x_col + 16u * b + hx;
      if (live_x0) {
        const float4 xf = *reinterpret_cast<const device float4*>(X + ulong(hy) * a.x_stride + xcol);
        left[0] = bfloat(xf.x); left[1] = bfloat(xf.y); left[2] = bfloat(xf.z); left[3] = bfloat(xf.w);
      }
      if (MODE == 2u) {
        if (live_x1) {
          const float4 xf = *reinterpret_cast<const device float4*>(X + ulong(hy + 8u) * a.x_stride + xcol);
          left[4] = bfloat(xf.x); left[5] = bfloat(xf.y); left[6] = bfloat(xf.z); left[7] = bfloat(xf.w);
        } else {
          left[4] = bfloat(0.0f); left[5] = bfloat(0.0f); left[6] = bfloat(0.0f); left[7] = bfloat(0.0f);
        }
      }
      op.run(left, right, acc);
    }
  }

  if (SK == 1u) {
    if (MODE == 0u) {
      if (hy == 0u) {
        TF_UNROLL
        for (uint e = 0u; e < 4u; ++e) {
          const uint c0 = o0 + hx + e;
          const uint c1 = o0 + 16u + hx + e;
          if (c0 < j.outs) {
            const float sum = acc[e] * glm_post_scale(W, j, j.out0 + c0);
            if (a.y_f32) reinterpret_cast<device float*>(Y)[j.y_col + c0] = sum;
            else reinterpret_cast<device bfloat*>(Y)[j.y_col + c0] = bfloat(sum);
          }
          if (c1 < j.outs) {
            const float sum = acc[8 + e] * glm_post_scale(W, j, j.out0 + c1);
            if (a.y_f32) reinterpret_cast<device float*>(Y)[j.y_col + c1] = sum;
            else reinterpret_cast<device bfloat*>(Y)[j.y_col + c1] = bfloat(sum);
          }
        }
      }
      return;
    }
    if (hy < rows) {
      TF_UNROLL
      for (uint e = 0u; e < 4u; ++e) {
        const uint c0 = o0 + hx + e;
        const uint c1 = o0 + 16u + hx + e;
        if (c0 < j.outs) {
          const float sum = acc[e] * glm_post_scale(W, j, j.out0 + c0);
          const ulong at_y = ulong(hy) * a.y_stride + j.y_col + c0;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
          else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
        }
        if (c1 < j.outs) {
          const float sum = acc[8 + e] * glm_post_scale(W, j, j.out0 + c1);
          const ulong at_y = ulong(hy) * a.y_stride + j.y_col + c1;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
          else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
        }
      }
    }
    if (MODE == 2u && (hy + 8u) < rows) {
      TF_UNROLL
      for (uint e = 0u; e < 4u; ++e) {
        const uint c0 = o0 + hx + e;
        const uint c1 = o0 + 16u + hx + e;
        if (c0 < j.outs) {
          const float sum = acc[4 + e] * glm_post_scale(W, j, j.out0 + c0);
          const ulong at_y = ulong(hy + 8u) * a.y_stride + j.y_col + c0;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
          else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
        }
        if (c1 < j.outs) {
          const float sum = acc[12 + e] * glm_post_scale(W, j, j.out0 + c1);
          const ulong at_y = ulong(hy + 8u) * a.y_stride + j.y_col + c1;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
          else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
        }
      }
    }
    return;
  }

  if (MODE == 0u) {
    if (hy == 0u) {
      TF_UNROLL
      for (uint e = 0u; e < 4u; ++e) {
        part[sg * 32u + hx + e] = acc[e];
        part[sg * 32u + 16u + hx + e] = acc[8 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
      const uint oo = o0 + lane;
      if (oo < j.outs) {
        float sum = part[lane];
        TF_UNROLL
        for (uint s = 1u; s < SK; ++s) sum += part[s * 32u + lane];
        sum *= glm_post_scale(W, j, j.out0 + oo);
        const ulong at_y = j.y_col + oo;
        if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
        else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
      }
    }
    return;
  }

  const uint n_lo = min(8u, rows);
  if (hy < n_lo) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      part[base + e] = acc[e];
      part[base + 16u + e] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rr = sg; rr < n_lo; rr += SK) {
    const uint oo = o0 + lane;
    if (oo < j.outs) {
      float sum = part[rr * 32u + lane];
      TF_UNROLL
      for (uint s = 1u; s < SK; ++s) sum += part[(s * 8u + rr) * 32u + lane];
      sum *= glm_post_scale(W, j, j.out0 + oo);
      const ulong at_y = ulong(rr) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
      else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
    }
  }
  if (MODE == 1u || rows <= 8u) return;

  const uint n_hi = rows - 8u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hy < n_hi) {
    const uint base = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (uint e = 0u; e < 4u; ++e) {
      part[base + e] = acc[4 + e];
      part[base + 16u + e] = acc[12 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint rr = sg; rr < n_hi; rr += SK) {
    const uint oo = o0 + lane;
    if (oo < j.outs) {
      float sum = part[rr * 32u + lane];
      TF_UNROLL
      for (uint s = 1u; s < SK; ++s) sum += part[(s * 8u + rr) * 32u + lane];
      sum *= glm_post_scale(W, j, j.out0 + oo);
      const ulong at_y = ulong(8u + rr) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at_y] = sum;
      else reinterpret_cast<device bfloat*>(Y)[at_y] = bfloat(sum);
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_dense_m5_1(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[256];
  glm_dense_m5_sk<0u, 8u>(X, W, jobs, groups, a, Y, g, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_dense_m5_8(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  glm_dense_m5_sk<1u, 8u>(X, W, jobs, groups, a, Y, g, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(256)]] void glm_dense_m5_16(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2048];
  glm_dense_m5_sk<2u, 8u>(X, W, jobs, groups, a, Y, g, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void glm_dense_m5_1_sk16(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[512];
  glm_dense_m5_sk<0u, 16u>(X, W, jobs, groups, a, Y, g, sg, lane, part);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void glm_dense_m5_8_sk16(
    const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
    constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
    uint g [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[4096];
  glm_dense_m5_sk<1u, 16u>(X, W, jobs, groups, a, Y, g, sg, lane, part);
}

// Fast M5 NAX prompt dense kernel: 4 simdgroups per TG cover 64 rows x 32 outputs, SK=1 (zero TG memory, zero barriers).
// All 4 simdgroups read the exact same 512 B weight tile in lockstep for 4x L1 cache reuse.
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
