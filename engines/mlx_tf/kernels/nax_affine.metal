// Metal 4.1 tensor-unit GEMMs over raw MLX 8-bit and 6-bit affine weights and raw BF16 linear weights.
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define UNROLL _Pragma("clang loop unroll(full)")

constant constexpr int NAX_GS = 64;
constant constexpr int NAX_NT = 32;
constant constexpr int NAX_SK = 4;
constant constexpr int NAX_SETS = 2;

struct NaxAffineParams {
  uint rows;
  uint N;
  uint K;
  uint ldx;
  uint ldo;
  uint bits;
  uint gs;
  uint sb_dtype;
  uint add_res;
};

inline float nax_load_sb(const device uchar* base, size_t idx, uint sb_dtype) {
  if (sb_dtype == 0u) return float(((const device bfloat*)base)[idx]);
  if (sb_dtype == 1u) return float(((const device half*)base)[idx]);
  return ((const device float*)base)[idx];
}

inline int nax_op_place(int k, int s, int j) { return (s * 2 + k) * 4 + j; }
inline int nax_acc_idx(int k, int s, int j) { return (k * NAX_SETS + s) * 4 + j; }

// 8-bit affine NAX GEMM (gs 64/128, K % 64 == 0, N % 32 == 0); grid (ceil(rows / ROWS), N / 32, 1) of 128.
template <int ROWS>
kernel void qmm_nax_u8_kernel(const device bfloat* X [[buffer(0)]],
                              const device uint8_t* W [[buffer(1)]],
                              const device uchar* scales [[buffer(2)]],
                              const device uchar* biases [[buffer(3)]],
                              device bfloat* Y [[buffer(4)]],
                              constant NaxAffineParams& p [[buffer(5)]],
                              uint2 grp [[threadgroup_position_in_grid]],
                              uint slice [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RUNS = ROWS / 8;
  constexpr int VALUES = RUNS * NAX_SETS * 4;
  const int row0 = (int)grp.x * ROWS;
  const int end_row = min(row0 + ROWS, (int)p.rows);
  if (row0 >= end_row) return;
  const int tile = (int)grp.y;
  const int G = (int)(p.K >> 6);
  const int n_groups = (int)(p.K / p.gs);
  const int g_shift = (p.gs == 128u) ? 1 : 0;
  const int first = G * (int)slice / NAX_SK;
  const int last = G * (int)(slice + 1) / NAX_SK;

  constexpr auto desc = matmul2d_descriptor(16, NAX_NT, NAX_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>((int)p.ldx, end_row));
  tensor<device uint8_t, dextents<int32_t, 2>, tensor_inline> ws((device uint8_t*)W, dextents<int32_t, 2>((int)p.K, (int)p.N));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(ws), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = tile * NAX_NT + c0;

  float C[VALUES];
  UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;
  threadgroup float xs_tg[NAX_SK][16];

  for (int g = first; g < last; g++) {
    const int sb_g = g >> g_shift;
    float sc[NAX_SETS][4];
    float bi[NAX_SETS][4];
    UNROLL for (int s = 0; s < NAX_SETS; s++) {
      UNROLL for (int j = 0; j < 4; j++) {
        const size_t sb_idx = (size_t)(n0 + 16 * s + j) * (size_t)n_groups + (size_t)sb_g;
        sc[s][j] = nax_load_sb(scales, sb_idx, p.sb_dtype);
        bi[s][j] = nax_load_sb(biases, sb_idx, p.sb_dtype);
      }
    }
    auto b = ws.slice(g * NAX_GS, tile * NAX_NT);
    UNROLL for (int part = 0; part < RUNS / 2; part++) {
      const int rb = row0 + part * 16;
      const int r_l = rb + (int)(lane >> 1);
      const uint h_l = lane & 1u;
      float ssum = 0.0f;
      if (r_l < end_row) {
        const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + (size_t)r_l * p.ldx + g * NAX_GS + h_l * 32u);
        float4 acc4 = float4(0.0f);
        UNROLL for (int wi = 0; wi < 8; wi++) acc4 += float4(xp[wi]);
        ssum = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);
      }
      ssum += simd_shuffle_xor(ssum, 1);
      if (h_l == 0u) xs_tg[slice][lane >> 1] = ssum;
      simdgroup_barrier(mem_flags::mem_threadgroup);

      auto a = xs.slice(g * NAX_GS, rb);
      LX.load(a);
      op.run(LX, b, P);

      const float xs0 = xs_tg[slice][r0];
      const float xs1 = xs_tg[slice][r0 + 8];
      UNROLL for (int s = 0; s < NAX_SETS; s++) {
        UNROLL for (int j = 0; j < 4; j++) {
          C[nax_acc_idx(part * 2, s, j)] = fma(sc[s][j], P[nax_op_place(0, s, j)], fma(bi[s][j], xs0, C[nax_acc_idx(part * 2, s, j)]));
          C[nax_acc_idx(part * 2 + 1, s, j)] = fma(sc[s][j], P[nax_op_place(1, s, j)], fma(bi[s][j], xs1, C[nax_acc_idx(part * 2 + 1, s, j)]));
        }
      }
    }
  }

  threadgroup float partial[(NAX_SK - 1) * VALUES * 32];
  if (slice > 0) {
    UNROLL for (int i = 0; i < VALUES; i++) partial[((slice - 1) * VALUES + i) * 32 + lane] = C[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0) return;

  UNROLL for (int s = 0; s < NAX_SK - 1; s++) {
    UNROLL for (int i = 0; i < VALUES; i++) C[i] += partial[(s * VALUES + i) * 32 + lane];
  }
  UNROLL for (int k = 0; k < RUNS; k++) {
    const int m = row0 + r0 + 8 * k;
    if (m < end_row) {
      device bfloat* out_row = Y + (size_t)m * p.ldo;
      UNROLL for (int s = 0; s < NAX_SETS; s++) {
        float4 fv = float4(C[nax_acc_idx(k, s, 0)], C[nax_acc_idx(k, s, 1)], C[nax_acc_idx(k, s, 2)], C[nax_acc_idx(k, s, 3)]);
        if (p.add_res != 0u) fv += float4(*(const device vec<bfloat, 4>*)(out_row + n0 + 16 * s));
        *(device vec<bfloat, 4>*)(out_row + n0 + 16 * s) = vec<bfloat, 4>(fv);
      }
    }
  }
}

template [[host_name("qmm_nax_u8_16")]] kernel void qmm_nax_u8_kernel<16>(
    const device bfloat*, const device uint8_t*, const device uchar*, const device uchar*, device bfloat*, constant NaxAffineParams&, uint2, uint, uint);
template [[host_name("qmm_nax_u8_32")]] kernel void qmm_nax_u8_kernel<32>(
    const device bfloat*, const device uint8_t*, const device uchar*, const device uchar*, device bfloat*, constant NaxAffineParams&, uint2, uint, uint);

// 6-bit affine NAX GEMM (gs 64): unpacks each 32x64 tile into 2 KiB of threadgroup memory per simdgroup.
kernel void qmm_nax_u6_16(const device bfloat* X [[buffer(0)]],
                          const device uint* W [[buffer(1)]],
                          const device uchar* scales [[buffer(2)]],
                          const device uchar* biases [[buffer(3)]],
                          device bfloat* Y [[buffer(4)]],
                          constant NaxAffineParams& p [[buffer(5)]],
                          uint2 grp [[threadgroup_position_in_grid]],
                          uint slice [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 16;
  constexpr int RUNS = 2;
  constexpr int VALUES = RUNS * NAX_SETS * 4;
  const int row0 = (int)grp.x * ROWS;
  const int end_row = min(row0 + ROWS, (int)p.rows);
  if (row0 >= end_row) return;
  const int tile = (int)grp.y;
  const int G = (int)(p.K >> 6);
  const int words_per_row = G * 12;
  const int first = G * (int)slice / NAX_SK;
  const int last = G * (int)(slice + 1) / NAX_SK;

  threadgroup uint8_t tw[NAX_SK][NAX_NT * NAX_GS]; // 8 KiB
  threadgroup float xs_tg[NAX_SK][16];

  constexpr auto desc = matmul2d_descriptor(16, NAX_NT, NAX_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>((int)p.ldx, end_row));
  tensor<threadgroup uint8_t, dextents<int32_t, 2>, tensor_inline> bt(tw[slice], dextents<int32_t, 2>(NAX_GS, NAX_NT));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, uint8_t, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(bt), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = tile * NAX_NT + c0;

  float C[VALUES];
  UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;

  const device uint* w_lane = W + (size_t)(tile * NAX_NT + (int)lane) * (size_t)words_per_row;
  threadgroup uint8_t* tw_lane = tw[slice] + (size_t)lane * NAX_GS;

  for (int g = first; g < last; g++) {
    // Lane 0..31 unpacks 1 row of 64 6-bit codes (12 uint32 words) into threadgroup uint8_t.
    const device uint* wp = w_lane + (size_t)g * 12u;
    UNROLL for (int q = 0; q < 4; q++) {
      const uint w0 = wp[q * 3 + 0];
      const uint w1 = wp[q * 3 + 1];
      const uint w2 = wp[q * 3 + 2];
      threadgroup uint8_t* dst = tw_lane + q * 16;
      dst[ 0] = (uint8_t)((w0      ) & 63u); dst[ 1] = (uint8_t)((w0 >>  6) & 63u);
      dst[ 2] = (uint8_t)((w0 >> 12) & 63u); dst[ 3] = (uint8_t)((w0 >> 18) & 63u);
      dst[ 4] = (uint8_t)((w0 >> 24) & 63u); dst[ 5] = (uint8_t)(((w0 >> 30) | (w1 << 2)) & 63u);
      dst[ 6] = (uint8_t)((w1 >>  4) & 63u); dst[ 7] = (uint8_t)((w1 >> 10) & 63u);
      dst[ 8] = (uint8_t)((w1 >> 16) & 63u); dst[ 9] = (uint8_t)((w1 >> 22) & 63u);
      dst[10] = (uint8_t)(((w1 >> 28) | (w2 << 4)) & 63u); dst[11] = (uint8_t)((w2 >>  2) & 63u);
      dst[12] = (uint8_t)((w2 >>  8) & 63u); dst[13] = (uint8_t)((w2 >> 14) & 63u);
      dst[14] = (uint8_t)((w2 >> 20) & 63u); dst[15] = (uint8_t)((w2 >> 26) & 63u);
    }

    const int r_l = row0 + (int)(lane >> 1);
    const uint h_l = lane & 1u;
    float ssum = 0.0f;
    if (r_l < end_row) {
      const device vec<bfloat, 4>* xp = (const device vec<bfloat, 4>*)(X + (size_t)r_l * p.ldx + g * NAX_GS + h_l * 32u);
      float4 acc4 = float4(0.0f);
      UNROLL for (int wi = 0; wi < 8; wi++) acc4 += float4(xp[wi]);
      ssum = (acc4[0] + acc4[1]) + (acc4[2] + acc4[3]);
    }
    ssum += simd_shuffle_xor(ssum, 1);
    if (h_l == 0u) xs_tg[slice][lane >> 1] = ssum;
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float sc[NAX_SETS][4];
    float bi[NAX_SETS][4];
    UNROLL for (int s = 0; s < NAX_SETS; s++) {
      UNROLL for (int j = 0; j < 4; j++) {
        const size_t sb_idx = (size_t)(n0 + 16 * s + j) * (size_t)G + (size_t)g;
        sc[s][j] = nax_load_sb(scales, sb_idx, p.sb_dtype);
        bi[s][j] = nax_load_sb(biases, sb_idx, p.sb_dtype);
      }
    }

    auto a = xs.slice(g * NAX_GS, row0);
    LX.load(a);
    op.run(LX, bt, P);
    const float xs0 = xs_tg[slice][r0];
    const float xs1 = xs_tg[slice][r0 + 8];
    UNROLL for (int s = 0; s < NAX_SETS; s++) {
      UNROLL for (int j = 0; j < 4; j++) {
        C[nax_acc_idx(0, s, j)] = fma(sc[s][j], P[nax_op_place(0, s, j)], fma(bi[s][j], xs0, C[nax_acc_idx(0, s, j)]));
        C[nax_acc_idx(1, s, j)] = fma(sc[s][j], P[nax_op_place(1, s, j)], fma(bi[s][j], xs1, C[nax_acc_idx(1, s, j)]));
      }
    }
  }

  threadgroup float partial[(NAX_SK - 1) * VALUES * 32];
  if (slice > 0) {
    UNROLL for (int i = 0; i < VALUES; i++) partial[((slice - 1) * VALUES + i) * 32 + lane] = C[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0) return;

  UNROLL for (int s = 0; s < NAX_SK - 1; s++) {
    UNROLL for (int i = 0; i < VALUES; i++) C[i] += partial[(s * VALUES + i) * 32 + lane];
  }
  UNROLL for (int k = 0; k < RUNS; k++) {
    const int m = row0 + r0 + 8 * k;
    if (m < end_row) {
      device bfloat* out_row = Y + (size_t)m * p.ldo;
      UNROLL for (int s = 0; s < NAX_SETS; s++) {
        float4 fv = float4(C[nax_acc_idx(k, s, 0)], C[nax_acc_idx(k, s, 1)], C[nax_acc_idx(k, s, 2)], C[nax_acc_idx(k, s, 3)]);
        if (p.add_res != 0u) fv += float4(*(const device vec<bfloat, 4>*)(out_row + n0 + 16 * s));
        *(device vec<bfloat, 4>*)(out_row + n0 + 16 * s) = vec<bfloat, 4>(fv);
      }
    }
  }
}

// Raw lossless BF16 NAX GEMM (rows > 1, K % 64 == 0, N % 32 == 0).
template <int ROWS>
kernel void bf16_linear_nax_kernel(const device bfloat* X [[buffer(0)]],
                                   const device bfloat* W [[buffer(1)]],
                                   device bfloat* Y [[buffer(2)]],
                                   constant NaxAffineParams& p [[buffer(3)]],
                                   uint2 grp [[threadgroup_position_in_grid]],
                                   uint slice [[simdgroup_index_in_threadgroup]],
                                   uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RUNS = ROWS / 8;
  constexpr int VALUES = RUNS * NAX_SETS * 4;
  const int row0 = (int)grp.x * ROWS;
  const int end_row = min(row0 + ROWS, (int)p.rows);
  if (row0 >= end_row) return;
  const int tile = (int)grp.y;
  const int G = (int)(p.K >> 6);
  const int first = G * (int)slice / NAX_SK;
  const int last = G * (int)(slice + 1) / NAX_SK;

  constexpr auto desc = matmul2d_descriptor(16, NAX_NT, NAX_GS, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> xs((device bfloat*)X, dextents<int32_t, 2>((int)p.ldx, end_row));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> ws((device bfloat*)W, dextents<int32_t, 2>((int)p.K, (int)p.N));
  auto LX = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto P = op.template get_destination_cooperative_tensor<remove_addrspace_t<decltype(LX)>, decltype(ws), float>();

  const auto home = P.get_multidimensional_index(ushort(0));
  const int c0 = home[0];
  const int r0 = home[1];
  const int n0 = tile * NAX_NT + c0;

  float C[VALUES];
  UNROLL for (int i = 0; i < VALUES; i++) C[i] = 0.0f;

  for (int g = first; g < last; g++) {
    auto b = ws.slice(g * NAX_GS, tile * NAX_NT);
    UNROLL for (int part = 0; part < RUNS / 2; part++) {
      auto a = xs.slice(g * NAX_GS, row0 + part * 16);
      LX.load(a);
      op.run(LX, b, P);
      UNROLL for (int s = 0; s < NAX_SETS; s++) {
        UNROLL for (int j = 0; j < 4; j++) {
          C[nax_acc_idx(part * 2, s, j)] += P[nax_op_place(0, s, j)];
          C[nax_acc_idx(part * 2 + 1, s, j)] += P[nax_op_place(1, s, j)];
        }
      }
    }
  }

  threadgroup float partial[(NAX_SK - 1) * VALUES * 32];
  if (slice > 0) {
    UNROLL for (int i = 0; i < VALUES; i++) partial[((slice - 1) * VALUES + i) * 32 + lane] = C[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0) return;

  UNROLL for (int s = 0; s < NAX_SK - 1; s++) {
    UNROLL for (int i = 0; i < VALUES; i++) C[i] += partial[(s * VALUES + i) * 32 + lane];
  }
  UNROLL for (int k = 0; k < RUNS; k++) {
    const int m = row0 + r0 + 8 * k;
    if (m < end_row) {
      device bfloat* out_row = Y + (size_t)m * p.ldo;
      UNROLL for (int s = 0; s < NAX_SETS; s++) {
        float4 fv = float4(C[nax_acc_idx(k, s, 0)], C[nax_acc_idx(k, s, 1)], C[nax_acc_idx(k, s, 2)], C[nax_acc_idx(k, s, 3)]);
        if (p.add_res != 0u) fv += float4(*(const device vec<bfloat, 4>*)(out_row + n0 + 16 * s));
        *(device vec<bfloat, 4>*)(out_row + n0 + 16 * s) = vec<bfloat, 4>(fv);
      }
    }
  }
}

template [[host_name("bf16_linear_nax_16")]] kernel void bf16_linear_nax_kernel<16>(
    const device bfloat*, const device bfloat*, device bfloat*, constant NaxAffineParams&, uint2, uint, uint);
template [[host_name("bf16_linear_nax_32")]] kernel void bf16_linear_nax_kernel<32>(
    const device bfloat*, const device bfloat*, device bfloat*, constant NaxAffineParams&, uint2, uint, uint);
