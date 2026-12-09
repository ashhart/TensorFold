// Dory 1.0 2DSD-DFlash ModelOpt NVFP4 (g=16, E2M1 + E4M3 scale + F32 global) Metal 4 FP16 NAX kernels.
#pragma METAL fp contract(off)

using namespace metal;

struct DoryFp4Args {
  uint rows, n, k, ldy;
  float global;
  uint pad;
};

struct DoryFp4PairArgs {
  uint rows, k, n0, n1, ldy0, ldy1;
  float g0, g1;
};

struct DoryFp4QkvArgs {
  uint rows, k, nq, nk, nv, ldyq, ldyk, ldyv;
  float gq, gk, gv;
  uint pad;
};

// Exact 0-ULP constant LUTs for E2M1 (16) and unsigned E4M3 (128) NVFP4 decode.
constant float c_dory_e2m1[16] = {
  0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};
constant float c_dory_e4m3[128] = {
  0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
  0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
  0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
  0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
  0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
  0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
  0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
  1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
  2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
  4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
  8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
  16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
  32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
  64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
  128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
  256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f, NAN
};

#define DORY_FP4_DECODE4_H(W16, SC, RIGHT, OFF)                       \
  do {                                                                \
    const uint q = uint(W16);                                         \
    const float sc = c_dory_e4m3[uint(SC) & 0x7Fu];                   \
    (RIGHT)[(OFF) + 0] = bfloat(c_dory_e2m1[q & 15u] * sc);           \
    (RIGHT)[(OFF) + 1] = bfloat(c_dory_e2m1[(q >> 4u) & 15u] * sc);   \
    (RIGHT)[(OFF) + 2] = bfloat(c_dory_e2m1[(q >> 8u) & 15u] * sc);   \
    (RIGHT)[(OFF) + 3] = bfloat(c_dory_e2m1[(q >> 12u) & 15u] * sc);  \
  } while (false)

template <uint MAX_M>
inline void dory_nvfp4_small_tile(
    const device bfloat* X,
    const device ushort* W,
    const device uchar* S,
    device bfloat* Y,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint w0,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 128u;
  const uint kb = K / 16u;
  const uint kw = K / 4u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint hx_w = hx >> 2u;
  const uint k_sg = sg * steps;

  const ulong kw8 = ulong(8u) * kw, kb8 = ulong(8u) * kb;
  const device ushort* wp0 = W + ulong(w0 + hy) * kw + k_sg * 4u + hx_w;
  const device uchar* sp0 = S + ulong(w0 + hy) * kb + k_sg;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const device bfloat* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  left[4] = bfloat(0.0f);
  left[5] = bfloat(0.0f);
  left[6] = bfloat(0.0f);
  left[7] = bfloat(0.0f);

  for (uint step = 0u; step < steps; ++step) {
    const bfloat4 lx0 = live0 ? *(const device bfloat4*)x0 : bfloat4(bfloat(0.0f));
    x0 += 16u;
    DORY_FP4_DECODE4_H(wp0[0], sp0[0], right, 0);
    DORY_FP4_DECODE4_H(wp0[kw8], sp0[kb8], right, 4);
    DORY_FP4_DECODE4_H(wp0[2u * kw8], sp0[2u * kb8], right, 8);
    DORY_FP4_DECODE4_H(wp0[3u * kw8], sp0[3u * kb8], right, 12);
    wp0 += 4u;
    sp0 += 1u;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base = (sg * MAX_M + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base + uint(e)] = acc[e];
      part[base + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * MAX_M + sg) * 32u + lane];
    Y[ulong(sg) * ldy + w0 + lane] = bfloat(v * global);
  }
}

inline void dory_nvfp4_m16_tile(
    const device bfloat* X,
    const device ushort* W,
    const device uchar* S,
    device bfloat* Y,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint w0,
    uint sg,
    uint lane,
    threadgroup float* part) {
  if (w0 >= n) return;
  const uint steps = K / 128u;
  const uint kb = K / 16u;
  const uint kw = K / 4u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint hx_w = hx >> 2u;
  const uint k_sg = sg * steps;

  const ulong kw8 = ulong(8u) * kw, kb8 = ulong(8u) * kb;
  const device ushort* wp0 = W + ulong(w0 + hy) * kw + k_sg * 4u + hx_w;
  const device uchar* sp0 = S + ulong(w0 + hy) * kb + k_sg;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < rows;
  const bool live1 = (hy + 8u) < rows;
  const device bfloat* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  const device bfloat* x1 = X + ulong(hy + 8u) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const bfloat4 lx0 = live0 ? *(const device bfloat4*)x0 : bfloat4(bfloat(0.0f));
    const bfloat4 lx1 = live1 ? *(const device bfloat4*)x1 : bfloat4(bfloat(0.0f));
    x0 += 16u;
    x1 += 16u;
    DORY_FP4_DECODE4_H(wp0[0], sp0[0], right, 0);
    DORY_FP4_DECODE4_H(wp0[kw8], sp0[kb8], right, 4);
    DORY_FP4_DECODE4_H(wp0[2u * kw8], sp0[2u * kb8], right, 8);
    DORY_FP4_DECODE4_H(wp0[3u * kw8], sp0[3u * kb8], right, 12);
    wp0 += 4u;
    sp0 += 1u;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float v = part[sg * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
    Y[ulong(sg) * ldy + w0 + lane] = bfloat(v * global);
  }
  if (rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg + 8u < rows) {
      float v = part[sg * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 8u; ++o) v += part[(o * 8u + sg) * 32u + lane];
      Y[ulong(sg + 8u) * ldy + w0 + lane] = bfloat(v * global);
    }
  }
}

// Exact 0-ULP IEEE-754 bitwise ALU decoders for burst 16-nibble/thread r64 unpack (zero constant-cache contention).
inline float dory_e2m1_f32(uint nib) {
  const uint s = (nib & 8u) << 28u;
  const uint mag = nib & 7u;
  const uint bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : (0x3F000000u + (mag << 22u)));
  return as_type<float>(s | bits);
}

inline float dory_e4m3_f32(uint raw) {
  const uint c = raw & 0x7Fu;
  const float norm = as_type<float>(0x3C000000u + (c << 20u));
  const float sub = float(c) * 0.001953125f;
  return (c == 0x7Fu) ? NAN : ((c < 8u) ? sub : norm);
}

// 64 rows/TG, 128 thr (4 SGs x 16 rows), 4608 B TG collaborative tg_w[32 * 72], 1 acc/SG (0 spill, 0 epilogue ba...
inline void dory_nvfp4_r64_tile(
    const device bfloat* X,
    const device ushort* W,
    const device uchar* S,
    device bfloat* Y,
    uint rows,
    uint n,
    uint K,
    uint ldy,
    float global,
    uint w0,
    uint r_base,
    uint sg,
    uint lane,
    threadgroup bfloat* tg_w) {
  if (w0 >= n || r_base >= rows) return;
  const uint kb = K / 16u;
  const uint kw = K / 4u;
  const uint tid = sg * 32u + lane;
  const uint wr = tid >> 2u;
  const uint gk = tid & 3u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint r_sg = r_base + sg * 16u;
  const bool live0 = (r_sg + hy) < rows;
  const bool live1 = (r_sg + 8u + hy) < rows;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const device ushort* w_row = W + ulong(w0 + wr) * kw;
  const device uchar* s_row = S + ulong(w0 + wr) * kb;
  threadgroup bfloat* dst_tg = tg_w + wr * 72u + gk * 16u;
  const device bfloat* x0_row = X + ulong(r_sg + hy) * K + hx;
  const device bfloat* x1_row = X + ulong(r_sg + 8u + hy) * K + hx;

  for (uint kt = 0u; kt < K; kt += 64u) {
    const uint kb_idx = (kt >> 4u) + gk;
    const device ushort* wp = w_row + ulong(kb_idx) * 4u;
    const float sc = dory_e4m3_f32(uint(s_row[kb_idx]));
    TF_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint q = uint(wp[j]);
      dst_tg[j * 4u + 0u] = bfloat(dory_e2m1_f32(q & 15u) * sc);
      dst_tg[j * 4u + 1u] = bfloat(dory_e2m1_f32((q >> 4u) & 15u) * sc);
      dst_tg[j * 4u + 2u] = bfloat(dory_e2m1_f32((q >> 8u) & 15u) * sc);
      dst_tg[j * 4u + 3u] = bfloat(dory_e2m1_f32((q >> 12u) & 15u) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_sg < rows) {
      TF_UNROLL
      for (uint ks = 0u; ks < 64u; ks += 16u) {
        const bfloat4 lx0 = live0 ? *(const device bfloat4*)(x0_row + kt + ks) : bfloat4(bfloat(0.0f));
        const bfloat4 lx1 = live1 ? *(const device bfloat4*)(x1_row + kt + ks) : bfloat4(bfloat(0.0f));
        const threadgroup bfloat* tw = tg_w + hy * 72u + ks + hx;
        const bfloat4 r0 = *(const threadgroup bfloat4*)(tw);
        const bfloat4 r1 = *(const threadgroup bfloat4*)(tw + 8u * 72u);
        const bfloat4 r2 = *(const threadgroup bfloat4*)(tw + 16u * 72u);
        const bfloat4 r3 = *(const threadgroup bfloat4*)(tw + 24u * 72u);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
        right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
        right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
        right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];
        op.run(left, right, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live0) {
    device bfloat* y0 = Y + ulong(r_sg + hy) * ldy + w0 + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      y0[e] = bfloat(acc[e] * global);
      y0[16 + e] = bfloat(acc[8 + e] * global);
    }
  }
  if (live1) {
    device bfloat* y1 = Y + ulong(r_sg + 8u + hy) * ldy + w0 + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      y1[e] = bfloat(acc[4 + e] * global);
      y1[16 + e] = bfloat(acc[12 + e] * global);
    }
  }
}

// Split-K4 FP16 NAX for N=2560 o/down (4 TGs x 4 SGs = 16 K-slices, 320 TGs = 5x64 cores, writes FP32 partials).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_sk4_m16(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint w0 = 32u * tg.x;
  const uint split_id = tg.z;
  if (w0 >= a.n) return;
  threadgroup float part[1024];
  const uint K = a.k;
  const uint steps = K / 256u;
  const uint kb = K / 16u;
  const uint kw = K / 4u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint hx_w = hx >> 2u;
  const uint k_sg = (split_id * 4u + sg) * steps;

  const ulong kw8 = ulong(8u) * kw, kb8 = ulong(8u) * kb;
  const device ushort* wp0 = W + ulong(w0 + hy) * kw + k_sg * 4u + hx_w;
  const device uchar* sp0 = S + ulong(w0 + hy) * kb + k_sg;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const bool live0 = hy < a.rows;
  const bool live1 = (hy + 8u) < a.rows;
  const device bfloat* x0 = X + ulong(hy) * K + hx + 16u * k_sg;
  const device bfloat* x1 = X + ulong(hy + 8u) * K + hx + 16u * k_sg;

  for (uint step = 0u; step < steps; ++step) {
    const bfloat4 lx0 = live0 ? *(const device bfloat4*)x0 : bfloat4(bfloat(0.0f));
    const bfloat4 lx1 = live1 ? *(const device bfloat4*)x1 : bfloat4(bfloat(0.0f));
    x0 += 16u;
    x1 += 16u;
    DORY_FP4_DECODE4_H(wp0[0], sp0[0], right, 0);
    DORY_FP4_DECODE4_H(wp0[kw8], sp0[kb8], right, 4);
    DORY_FP4_DECODE4_H(wp0[2u * kw8], sp0[2u * kb8], right, 8);
    DORY_FP4_DECODE4_H(wp0[3u * kw8], sp0[3u * kb8], right, 12);
    wp0 += 4u;
    sp0 += 1u;
    left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
    left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
    op.run(left, right, acc);
  }

  if (live0) {
    const uint base0 = (sg * 8u + hy) * 32u + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      part[base0 + uint(e)] = acc[e];
      part[base0 + 16u + uint(e)] = acc[8 + e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint r = sg; r < min(a.rows, 8u); r += 4u) {
    float v = part[r * 32u + lane];
    TF_UNROLL
    for (uint o = 1u; o < 4u; ++o) v += part[(o * 8u + r) * 32u + lane];
    sums[(ulong(split_id) * a.rows + r) * a.ldy + w0 + lane] = v;
  }
  if (a.rows > 8u) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (live1) {
      const uint base1 = (sg * 8u + hy) * 32u + hx;
      TF_UNROLL
      for (short e = 0; e < 4; ++e) {
        part[base1 + uint(e)] = acc[4 + e];
        part[base1 + 16u + uint(e)] = acc[12 + e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r + 8u < a.rows; r += 4u) {
      float v = part[r * 32u + lane];
      TF_UNROLL
      for (uint o = 1u; o < 4u; ++o) v += part[(o * 8u + r) * 32u + lane];
      sums[(ulong(split_id) * a.rows + r + 8u) * a.ldy + w0 + lane] = v;
    }
  }
}

// Split-K4 64 rows/TG, 128 thr (4 SGs x 16 rows), 4608 B TG collaborative tg_w[32 * 72], FP32 partials.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_nvfp4_sk4_pf(
    const device bfloat* X [[buffer(0)]],
    const device ushort* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    constant DoryFp4Args& a [[buffer(3)]],
    device float* sums [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint w0 = 32u * tg.x;
  const uint r_base = 64u * tg.y;
  const uint split_id = tg.z;
  if (w0 >= a.n || r_base >= a.rows) return;
  threadgroup bfloat tg_w[32 * 72];
  const uint K = a.k;
  const uint k_slice = K / 4u;
  const uint k_start = split_id * k_slice;
  const uint k_end = k_start + k_slice;
  const uint kb = K / 16u;
  const uint kw = K / 4u;
  const uint tid = sg * 32u + lane;
  const uint wr = tid >> 2u;
  const uint gk = tid & 3u;
  const short2 home = tfp::frag_home(ushort(lane));
  const uint hx = uint(home.x), hy = uint(home.y);
  const uint r_sg = r_base + sg * 16u;
  const bool live0 = (r_sg + hy) < a.rows;
  const bool live1 = (r_sg + 8u + hy) < a.rows;

  using namespace mpp::tensor_ops;
  constexpr auto shape = matmul2d_descriptor(16, 32, 16, false, true, false,
                                             matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<shape, execution_simdgroup> op;
  auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
  auto acc = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>,
                                                            metal::remove_addrspace_t<decltype(right)>, float>();
  TF_UNROLL
  for (short e = 0; e < 16; ++e) acc[e] = 0.0f;

  const device ushort* w_row = W + ulong(w0 + wr) * kw;
  const device uchar* s_row = S + ulong(w0 + wr) * kb;
  threadgroup bfloat* dst_tg = tg_w + wr * 72u + gk * 16u;
  const device bfloat* x0_row = X + ulong(r_sg + hy) * K + hx;
  const device bfloat* x1_row = X + ulong(r_sg + 8u + hy) * K + hx;

  for (uint kt = k_start; kt < k_end; kt += 64u) {
    const uint kb_idx = (kt >> 4u) + gk;
    const device ushort* wp = w_row + ulong(kb_idx) * 4u;
    const float sc = dory_e4m3_f32(uint(s_row[kb_idx]));
    TF_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      const uint q = uint(wp[j]);
      dst_tg[j * 4u + 0u] = bfloat(dory_e2m1_f32(q & 15u) * sc);
      dst_tg[j * 4u + 1u] = bfloat(dory_e2m1_f32((q >> 4u) & 15u) * sc);
      dst_tg[j * 4u + 2u] = bfloat(dory_e2m1_f32((q >> 8u) & 15u) * sc);
      dst_tg[j * 4u + 3u] = bfloat(dory_e2m1_f32((q >> 12u) & 15u) * sc);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (r_sg < a.rows) {
      TF_UNROLL
      for (uint ks = 0u; ks < 64u; ks += 16u) {
        const bfloat4 lx0 = live0 ? *(const device bfloat4*)(x0_row + kt + ks) : bfloat4(bfloat(0.0f));
        const bfloat4 lx1 = live1 ? *(const device bfloat4*)(x1_row + kt + ks) : bfloat4(bfloat(0.0f));
        const threadgroup bfloat* tw = tg_w + hy * 72u + ks + hx;
        const bfloat4 r0 = *(const threadgroup bfloat4*)(tw);
        const bfloat4 r1 = *(const threadgroup bfloat4*)(tw + 8u * 72u);
        const bfloat4 r2 = *(const threadgroup bfloat4*)(tw + 16u * 72u);
        const bfloat4 r3 = *(const threadgroup bfloat4*)(tw + 24u * 72u);
        left[0] = lx0[0]; left[1] = lx0[1]; left[2] = lx0[2]; left[3] = lx0[3];
        left[4] = lx1[0]; left[5] = lx1[1]; left[6] = lx1[2]; left[7] = lx1[3];
        right[0] = r0[0]; right[1] = r0[1]; right[2] = r0[2]; right[3] = r0[3];
        right[4] = r1[0]; right[5] = r1[1]; right[6] = r1[2]; right[7] = r1[3];
        right[8] = r2[0]; right[9] = r2[1]; right[10] = r2[2]; right[11] = r2[3];
        right[12] = r3[0]; right[13] = r3[1]; right[14] = r3[2]; right[15] = r3[3];
        op.run(left, right, acc);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (live0) {
    device float* y0 = sums + (ulong(split_id) * a.rows + r_sg + hy) * a.ldy + w0 + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      y0[e] = acc[e];
      y0[16 + e] = acc[8 + e];
    }
  }
  if (live1) {
    device float* y1 = sums + (ulong(split_id) * a.rows + r_sg + 8u + hy) * a.ldy + w0 + hx;
    TF_UNROLL
    for (short e = 0; e < 4; ++e) {
      y1[e] = acc[4 + e];
      y1[16 + e] = acc[12 + e];
    }
  }
}

#define DORY_FP4_SINGLE_SMALL(NAME, MAX_M, NP)                                               \
  [[kernel, max_total_threads_per_threadgroup(256)]] void NAME(                              \
      const device bfloat* X [[buffer(0)]],                                                  \
      const device ushort* W [[buffer(1)]],                                                  \
      const device uchar* S [[buffer(2)]],                                                   \
      constant DoryFp4Args& a [[buffer(3)]],                                                 \
      device bfloat* Y [[buffer(4)]],                                                        \
      uint2 tg [[threadgroup_position_in_grid]],                                             \
      uint sg [[simdgroup_index_in_threadgroup]],                                            \
      uint lane [[thread_index_in_simdgroup]]) {                                             \
    threadgroup float part[NP];                                                              \
    dory_nvfp4_small_tile<MAX_M>(X, W, S, Y, a.rows, a.n, a.k, a.ldy, a.global,              \
                                 32u * tg.x, sg, lane, part);                                \
  }

DORY_FP4_SINGLE_SMALL(tf_dory_nvfp4_m1, 1u, 256)
DORY_FP4_SINGLE_SMALL(tf_dory_nvfp4_m2, 2u, 512)
DORY_FP4_SINGLE_SMALL(tf_dory_nvfp4_m4, 4u, 1024)
DORY_FP4_SINGLE_SMALL(tf_dory_nvfp4_m8, 8u, 2048)
