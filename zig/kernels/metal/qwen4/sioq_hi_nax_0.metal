#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define Q4_HI_UNROLL _Pragma("clang loop unroll(full)")

struct HiRotArgs {
  uint rows, cols, rot_width, has_signs;
};

struct HiLinearArgs {
  uint rows, n, k, tier, scale_mode, ldy, col_off, pad2;
};

constant int8_t SIOQ_NAX_HSQ4_G16_TAB[256] = {
    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

// Single-pass FWHT + per-row INT8 activation quant for Direct-NAX GEMM. Grid:(rows,1,1) TG:(128,1,1)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_rot_quant_a8(
    const device bfloat* X     [[buffer(0)]],
    const device float* signsR [[buffer(1)]],
    device int8_t*       A_i8  [[buffer(2)]],
    device float*        A_sc  [[buffer(3)]],
    constant HiRotArgs&  a     [[buffer(4)]],
    uint                 row   [[threadgroup_position_in_grid]],
    uint                 tid   [[thread_index_in_threadgroup]])
{
  if (row >= a.rows) return;
  const uint K = a.cols;
  const uint rw = a.rot_width;
  const device bfloat* src = X + ulong(row) * ulong(K);
  device int8_t* dst = A_i8 + ulong(row) * ulong(K);

  threadgroup float tg[4096];
  threadgroup float sg_max[4];
  float local_max = 0.0f;

  if (rw <= 1u) {
    for (uint i = tid; i < K; i += 128u) {
      local_max = metal::max(local_max, metal::fabs(float(src[i])));
    }
    const float sm = simd_max(local_max);
    if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) A_sc[row] = sc;
    for (uint i = tid; i < K; i += 128u) {
      dst[i] = int8_t(metal::clamp(metal::rint(float(src[i]) * inv_sc), -127.0f, 127.0f));
    }
    return;
  }

  if (K <= 4096u) {
    const uint nblk = K / rw;
    const float inv_sq = rsqrt(float(rw));
    for (uint b = 0u; b < nblk; ++b) {
      const uint c0 = b * rw;
      for (uint i = tid; i < rw; i += 128u) {
        float v = float(src[c0 + i]);
        tg[c0 + i] = (a.has_signs != 0u) ? (v * signsR[c0 + i]) : v;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const uint half_w = rw >> 1u;
      for (uint len = 1u; len < rw; len <<= 1u) {
        const uint mask = len - 1u;
        for (uint p = tid; p < half_w; p += 128u) {
          const uint g = p / len;
          const uint o = p & mask;
          const uint i0 = c0 + (g * (len << 1u)) + o;
          const uint i1 = i0 + len;
          const float x0 = tg[i0];
          const float x1 = tg[i1];
          tg[i0] = x0 + x1;
          tg[i1] = x0 - x1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      for (uint i = tid; i < rw; i += 128u) {
        const float v = tg[c0 + i] * inv_sq;
        tg[c0 + i] = v;
        local_max = metal::max(local_max, metal::fabs(v));
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float sm = simd_max(local_max);
    if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
    if (tid == 0u) A_sc[row] = sc;
    for (uint i = tid; i < K; i += 128u) {
      dst[i] = int8_t(metal::clamp(metal::rint(tg[i] * inv_sc), -127.0f, 127.0f));
    }
  } else {
    const uint nblk = K / rw;
    const float inv_sq = rsqrt(float(rw));
    for (uint pass = 0u; pass < 2u; ++pass) {
      float inv_sc = 0.0f;
      if (pass == 1u) {
        const float sm = simd_max(local_max);
        if ((tid & 31u) == 0u) sg_max[tid >> 5u] = sm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float amax = metal::max(metal::max(sg_max[0], sg_max[1]), metal::max(sg_max[2], sg_max[3]));
        const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
        inv_sc = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        if (tid == 0u) A_sc[row] = sc;
      }
      for (uint b = 0u; b < nblk; ++b) {
        const uint c0 = b * rw;
        for (uint i = tid; i < rw; i += 128u) {
          float v = float(src[c0 + i]);
          tg[i] = (a.has_signs != 0u) ? (v * signsR[c0 + i]) : v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint half_w = rw >> 1u;
        for (uint len = 1u; len < rw; len <<= 1u) {
          const uint mask = len - 1u;
          for (uint p = tid; p < half_w; p += 128u) {
            const uint g = p / len;
            const uint o = p & mask;
            const uint i0 = (g * (len << 1u)) + o;
            const uint i1 = i0 + len;
            const float x0 = tg[i0];
            const float x1 = tg[i1];
            tg[i0] = x0 + x1;
            tg[i1] = x0 - x1;
          }
          threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (pass == 0u) {
          for (uint i = tid; i < rw; i += 128u) {
            local_max = metal::max(local_max, metal::fabs(tg[i] * inv_sq));
          }
        } else {
          for (uint i = tid; i < rw; i += 128u) {
            dst[c0 + i] = int8_t(metal::clamp(metal::rint((tg[i] * inv_sq) * inv_sc), -127.0f, 127.0f));
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  }
}

// Direct-NAX HI8 (HI_ROW_F16 / HI_G128_F16) 32x64 (4 SGs = 128 threads, 8 KB TG SRAM, zero reg spill) -> BF16 Y
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hi8(
    const device int8_t* A_i8   [[buffer(0)]],
    const device float*  A_sc   [[buffer(1)]],
    const device int8_t* W_data [[buffer(2)]],
    const device half*   W_sc   [[buffer(3)]],
    device bfloat*       Y      [[buffer(4)]],
    constant HiLinearArgs& a    [[buffer(5)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint  sg                    [[simdgroup_index_in_threadgroup]],
    uint  lane                  [[thread_index_in_simdgroup]])
{
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.rows || col0 >= a.n) return;
  const uint live_rows = metal::min(32u, a.rows - row0);
  const uint live_cols = metal::min(64u, a.n - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.k >> 7u;
  const bool w_per_blk = (a.scale_mode == 12u);

  threadgroup int8_t tg_w[64 * 128];
  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  Q4_HI_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      blk_acc[e] = 0;
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device int8_t* w_row = W_data + size_t(wr_src) * a.k;
  const bool ws_valid = (tn + lane < live_cols);
  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;

  for (uint kb = 0u; kb < nb; ++kb) {
    threadgroup uint4* dst16 = (threadgroup uint4*)(tg_w + r_loc * 128u + half_k * 64u);
    const device uint4* src16 = (const device uint4*)(w_row + size_t(kb) * 128u + half_k * 64u);
    dst16[0] = src16[0]; dst16[1] = src16[1]; dst16[2] = src16[2]; dst16[3] = src16[3];
    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    if (w_per_blk) {
      op_mul.run(a_sl, b_sl, blk_acc);
      Q4_HI_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), simd_shuffle(ws_lane, cc_loc[e]), f_acc[e]);
      }
    } else {
      op_acc.run(a_sl, b_sl, blk_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  Q4_HI_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const uint cc = tn + uint(cc_loc[e]);
      const uint rr = tm + uint(rr_loc[e]);
      if (cc < live_cols && rr < live_rows) {
        float v = w_per_blk ? (f_acc[e] * A_sc[row0 + rr]) : ((float(blk_acc[e]) * A_sc[row0 + rr]) * float(W_sc[col0 + cc]));
        Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
      }
    }
  }
}

// Direct-NAX HI6 (HI_ROW_F16/HI_G128_F16/HI6_LUT64_G128) 32x64 (4 SGs, 8 KB TG, 0 B spill) -> BF16 Y
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hi6(
    const device int8_t*  A_i8   [[buffer(0)]],
    const device float*   A_sc   [[buffer(1)]],
    const device uint8_t* W_data [[buffer(2)]],
    const device uint8_t* W_sc_b [[buffer(3)]],
    device bfloat*        Y      [[buffer(4)]],
    constant HiLinearArgs& a     [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 32u;
  if (row0 >= a.rows || col0 >= a.n) return;
  const uint live_rows = metal::min(32u, a.rows - row0);
  const uint live_cols = metal::min(64u, a.n - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 16u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.k >> 7u;
  const size_t lo_bytes = size_t(a.k >> 1u);
  const size_t row_stride = lo_bytes + size_t(a.k >> 2u);
  const bool is_lut64 = (a.scale_mode == 22u);
  const bool w_per_blk = (a.scale_mode == 12u) || is_lut64;
  const device int8_t* lut64 = (const device int8_t*)W_sc_b;
  const device half* W_sc = is_lut64 ? (const device half*)(W_sc_b + 64u) : (const device half*)W_sc_b;

  threadgroup int8_t tg_w[64 * 128];
  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  constexpr auto shape_acc = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  matmul2d<shape_acc, execution_simdgroup> op_acc;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 16>(0, int32_t(row0 + tm));
  auto b0 = b_ten.template slice<128, 32>(0, int32_t(tn));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc[16];
  ushort rr_loc[16];
  ushort cc_loc[16];
  Q4_HI_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc[e] = 0.0f;
    if (e < cap) {
      blk_acc[e] = 0;
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }

  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* row_p = W_data + size_t(wr_src) * row_stride;
  const bool ws_valid = (tn + lane < live_cols);
  const device half* ws_lane_ptr = (w_per_blk && ws_valid) ? (W_sc + size_t(col0 + tn + lane) * nb) : nullptr;

  for (uint kb = 0u; kb < nb; ++kb) {
    for (uint q2 = 0u; q2 < 2u; ++q2) {
      const uint q_k = half_k * 2u + q2;
      threadgroup uint32_t* dst32 = (threadgroup uint32_t*)(tg_w + r_loc * 128u + q_k * 32u);
      const uint kk = (kb << 7u) + q_k * 32u;
      const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
      const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
      const uint32_t lo_arr[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
      const uint32_t hi_arr[2] = { hi_v.x, hi_v.y };
      Q4_HI_UNROLL
      for (uint g = 0u; g < 4u; ++g) {
        const uint32_t lv = lo_arr[g];
        const uint32_t hv = (hi_arr[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
        const uint32_t b0b = lv & 0xFFu, b1b = (lv >> 8u) & 0xFFu;
        const uint32_t b2b = (lv >> 16u) & 0xFFu, b3b = lv >> 24u;
        const uint32_t h0 = hv & 0xFFu, h1 = hv >> 8u;
        if (is_lut64) {
          threadgroup char4* dst4 = (threadgroup char4*)dst32;
          dst4[g * 2u + 0u] = char4(
              lut64[(b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)],
              lut64[(b0b >> 4u)  | (((h0 >> 2u) & 3u) << 4u)],
              lut64[(b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)],
              lut64[(b1b >> 4u)  | (((h0 >> 6u) & 3u) << 4u)]);
          dst4[g * 2u + 1u] = char4(
              lut64[(b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)],
              lut64[(b2b >> 4u)  | (((h1 >> 2u) & 3u) << 4u)],
              lut64[(b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)],
              lut64[(b3b >> 4u)  | (((h1 >> 6u) & 3u) << 4u)]);
        } else {
          const uint32_t p0 = (b0b & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                            | (((b0b >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                            | (((b1b & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                            | (((b1b >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
          const uint32_t p1 = (b2b & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                            | (((b2b >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                            | (((b3b & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                            | (((b3b >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
          dst32[g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
          dst32[g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
        }
      }
    }
    const float ws_lane = (w_per_blk && ws_valid) ? float(ws_lane_ptr[kb]) : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl = a_dev.template slice<128, 16>(int32_t(kb * 128u), int32_t(row0 + tm));
    auto b_sl = b_ten.template slice<128, 32>(0, int32_t(tn));
    if (w_per_blk) {
      op_mul.run(a_sl, b_sl, blk_acc);
      Q4_HI_UNROLL
      for (uint e = 0u; e < 16u; ++e) {
        if (e < cap) f_acc[e] = fma(float(blk_acc[e]), simd_shuffle(ws_lane, cc_loc[e]), f_acc[e]);
      }
    } else {
      op_acc.run(a_sl, b_sl, blk_acc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  Q4_HI_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    if (e < cap) {
      const uint cc = tn + uint(cc_loc[e]);
      const uint rr = tm + uint(rr_loc[e]);
      if (cc < live_cols && rr < live_rows) {
        float v = w_per_blk ? (f_acc[e] * A_sc[row0 + rr]) : ((float(blk_acc[e]) * A_sc[row0 + rr]) * float(W_sc[col0 + cc]));
        Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
      }
    }
  }
}

// Direct-NAX HSQ4 (Unif-G8 scale_mode==14 OR Gauss-G16 scale_mode==8) 64x64 32x32x128 matmul2d -> BF16 Y
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_hi_nax_hsq4(
    const device int8_t*  A_i8   [[buffer(0)]],
    const device float*   A_sc   [[buffer(1)]],
    const device uint8_t* W_data [[buffer(2)]],
    const device uint8_t* W_sc   [[buffer(3)]],
    device bfloat*        Y      [[buffer(4)]],
    constant HiLinearArgs& a     [[buffer(5)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint  sg                     [[simdgroup_index_in_threadgroup]],
    uint  lane                   [[thread_index_in_simdgroup]])
{
  const uint col0 = tgid.x * 64u;
  const uint row0 = tgid.y * 64u;
  if (row0 >= a.rows || col0 >= a.n) return;
  const uint live_rows = metal::min(64u, a.rows - row0);
  const uint live_cols = metal::min(64u, a.n - col0);
  const uint t = sg * 32u + lane;
  const uint r_loc = t >> 1u;
  const uint half_k = t & 1u;
  const uint tm = 32u * (sg >> 1u);
  const uint tn = 32u * (sg & 1u);
  const uint nb = a.k >> 7u;
  const bool is_u8 = (a.scale_mode == 14u);

  threadgroup int8_t tg_w[2][64 * 128];
  constexpr auto shape_acc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape_acc, execution_simdgroup> op_acc;
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> a_dev((device int8_t*)A_i8, dextents<int32_t, 2>(int32_t(a.k), int32_t(a.rows)));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten0(tg_w[0], dextents<int32_t, 2>(128, 64));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten1(tg_w[1], dextents<int32_t, 2>(128, 64));
  auto a0 = a_dev.template slice<128, 32>(0, int32_t(row0 + tm));
  auto b0 = b_ten0.template slice<128, 32>(0, int32_t(tn));
  auto acc = op_acc.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(a0)>, metal::remove_addrspace_t<decltype(b0)>, int32_t>();
  const uint cap = acc.get_capacity();
  Q4_HI_UNROLL
  for (uint e = 0u; e < cap; ++e) acc[e] = 0;

  const device half* super_f16 = (const device half*)W_sc;
  const device uint8_t* sub_base = W_sc + size_t(a.n) * 2u;
  const uint wr_src = col0 + (r_loc < live_cols ? r_loc : 0u);
  const device uint8_t* wc_base = W_data + size_t(wr_src) * (a.k >> 1u) + half_k * 32u;
  const device uint8_t* ws_base = sub_base + size_t(wr_src) * (a.k >> 5u) + half_k * 2u;

  for (uint b = 0u; b < nb; ++b) {
    const uint ping = b & 1u;
    threadgroup char4* tgw4 = (threadgroup char4*)(tg_w[ping] + r_loc * 128u + half_k * 64u);
    const device uint8_t* cp = wc_base + size_t(b) * 64u;
    const device uint8_t* sp = ws_base + size_t(b) * 4u;
    const uint8_t sp0 = sp[0];
    const uint8_t sp1 = sp[1];
    if (is_u8) {
      const int m2[8] = {
        2 * (4 - int((sp0 >> 0u) & 3u)), 2 * (4 - int((sp0 >> 2u) & 3u)),
        2 * (4 - int((sp0 >> 4u) & 3u)), 2 * (4 - int((sp0 >> 6u) & 3u)),
        2 * (4 - int((sp1 >> 0u) & 3u)), 2 * (4 - int((sp1 >> 2u) & 3u)),
        2 * (4 - int((sp1 >> 4u) & 3u)), 2 * (4 - int((sp1 >> 6u) & 3u))
      };
      Q4_HI_UNROLL
      for (int g = 0; g < 8; ++g) {
        const int mg2 = m2[g];
        const uint8_t b0 = cp[g * 4 + 0], b1 = cp[g * 4 + 1], b2 = cp[g * 4 + 2], b3 = cp[g * 4 + 3];
        tgw4[g * 2 + 0] = char4(int8_t((2 * int(b0 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b0 >> 4u) - 15) * mg2),
                                int8_t((2 * int(b1 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b1 >> 4u) - 15) * mg2));
        tgw4[g * 2 + 1] = char4(int8_t((2 * int(b2 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b2 >> 4u) - 15) * mg2),
                                int8_t((2 * int(b3 & 0x0Fu) - 15) * mg2), int8_t((2 * int(b3 >> 4u) - 15) * mg2));
      }
    } else {
      const device uint32_t* cp32 = (const device uint32_t*)cp;
      const uint32_t m_off[4] = { uint32_t(sp0 & 0x0Fu) << 4u, uint32_t(sp0 >> 4u) << 4u,
                                  uint32_t(sp1 & 0x0Fu) << 4u, uint32_t(sp1 >> 4u) << 4u };
      Q4_HI_UNROLL
      for (int g = 0; g < 4; ++g) {
        const constant int8_t* rl = SIOQ_NAX_HSQ4_G16_TAB + m_off[g];
        const uint32_t w0 = cp32[g * 2 + 0], w1 = cp32[g * 2 + 1];
        tgw4[g * 4 + 0] = char4(rl[(w0 >> 0u) & 0x0Fu], rl[(w0 >> 4u) & 0x0Fu], rl[(w0 >> 8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 1] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
        tgw4[g * 4 + 2] = char4(rl[(w1 >> 0u) & 0x0Fu], rl[(w1 >> 4u) & 0x0Fu], rl[(w1 >> 8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
        tgw4[g * 4 + 3] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto a_sl = a_dev.template slice<128, 32>(int32_t(b * 128u), int32_t(row0 + tm));
    if (ping == 0u) { auto b_sl = b_ten0.template slice<128, 32>(0, int32_t(tn)); op_acc.run(a_sl, b_sl, acc); }
    else            { auto b_sl = b_ten1.template slice<128, 32>(0, int32_t(tn)); op_acc.run(a_sl, b_sl, acc); }
  }
  Q4_HI_UNROLL
  for (uint e = 0u; e < cap; ++e) {
    const auto idx = acc.get_multidimensional_index(e);
    const uint cc = tn + uint(idx[0]);
    const uint rr = tm + uint(idx[1]);
    if (cc < live_cols && rr < live_rows) {
      float v = (float(acc[e]) * A_sc[row0 + rr]) * float(super_f16[col0 + cc]);
      Y[ulong(row0 + rr) * ulong(a.ldy) + ulong(a.col_off) + (col0 + cc)] = bfloat(v);
    }
  }
}
