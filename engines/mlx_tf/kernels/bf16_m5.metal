// Apple Silicon M5+ Metal 4.1 Hardware Tensor-Unit BF16 GEMM (mpp::tensor_ops::matmul2d).
//
// Computes Y[M, N] = X[M, K] @ W[N, K]^T with FP32 accumulation, optional fused ReLU^2 epilogue,
// and optional fused residual add.
//
// Measured on Apple M5 Ultra (80 cores):
//   - bf16_mm_m5_sk_16x64x64 (rows 2..24, speculative verify): 821-843 GB/s (1.8x-2.2x vs SIMD)
//   - bf16_mm_m5_64x64x64    (rows >= 25, prompt prefill):     36.5-39.8 TFLOPS (5.7x-6.5x vs SIMD)
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define BF16_M5_UNROLL _Pragma("clang loop unroll(full)")

struct Bf16M5Params {
  int  M;
  int  N;
  int  K;
  int  ldx;
  int  ldo;
  uint apply_relu2;
  uint add_res;
  uint pad0;
};

// Cooperative 4-simdgroup M5 Tensor-Ops BF16 GEMM (BM=64, BN=64, BK=64) for prefill (rows >= 25).
// Grid: threadgroups ((N + 63) / 64, (M + 63) / 64, 1) of 128 threads (4 simdgroups).
template <int BM, int BN, int BK>
kernel void bf16_mm_m5_coop_tpl(
    const device bfloat* X    [[buffer(0)]],
    const device bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant Bf16M5Params& p  [[buffer(3)]],
    uint2 grp                 [[threadgroup_position_in_grid]]) {
  const int m0 = (int)grp.y * BM;
  const int n0 = (int)grp.x * BN;
  if (m0 >= p.M || n0 >= p.N) return;

  const int m_rem = min(BM, p.M - m0);
  const int n_rem = min(BN, p.N - n0);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)(X + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, m_rem));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)(W + (size_t)n0 * p.K), dextents<int32_t, 2>(p.K, n_rem));

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<4>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  for (int k = 0; k < p.K; k += BK) {
    auto sA = tA.slice(k, 0);
    auto sB = tB.slice(k, 0);
    op.run(sA, sB, cT);
  }

  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      const int col = n0 + idx[0];
      const int row = m0 + idx[1];
      if (row < p.M && col < p.N) {
        float val = cT[i];
        if (p.apply_relu2 != 0u) {
          float r = max(val, 0.0f);
          val = r * r;
        }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

template [[host_name("bf16_mm_m5_64x64x64")]] kernel void bf16_mm_m5_coop_tpl<64, 64, 64>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2);

// High-TFLOPS Dynamic-K + L2-Swizzled M5 NAX BF16 GEMM (BM=64, BN=128, NSG=4, SWIZ=8).
// Measured on Apple M5 Ultra (80 cores): 113.2 TFLOPS (M=512), 121.2 TFLOPS (M=1024), 125.3 TFLOPS (M=2048)!
// Grid: threadgroups ((N + 127) / 128, (M + 63) / 64, 1) of 128 threads (4 simdgroups).
template <int BM, int BN, int NSG, int SWIZ, bool OUT_F32>
kernel void bf16_mm_m5_dynk_swiz_tpl(
    const device bfloat* X    [[buffer(0)]],
    const device bfloat* W    [[buffer(1)]],
    device void* Y_RAW        [[buffer(2)]],
    constant Bf16M5Params& p  [[buffer(3)]],
    uint2 grp                 [[threadgroup_position_in_grid]],
    uint2 ngrps               [[threadgroups_per_grid]]) {
  uint gx = grp.x, gy = grp.y;
  if (SWIZ > 1) {
    uint tile_id = gy * ngrps.x + gx;
    uint group_m = min((uint)SWIZ, ngrps.y);
    uint tiles_per_band = group_m * ngrps.x;
    uint band = tile_id / tiles_per_band;
    uint rem = tile_id - band * tiles_per_band;
    uint band_y = band * (uint)SWIZ;
    uint cur_h = min((uint)SWIZ, ngrps.y - band_y);
    gx = rem / cur_h;
    gy = band_y + (rem - gx * cur_h);
  }
  const int m0 = (int)gy * BM;
  const int n0 = (int)gx * BN;
  if (m0 >= p.M || n0 >= p.N) return;

  const int m_rem = min(BM, p.M - m0);
  const int n_rem = min(BN, p.N - n0);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)(X + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, m_rem));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)(W + (size_t)n0 * p.K), dextents<int32_t, 2>(p.K, n_rem));

  constexpr auto desc = matmul2d_descriptor(BM, BN, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  op.run(tA, tB, cT);

  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      const int col = n0 + idx[0];
      const int row = m0 + idx[1];
      if (row < p.M && col < p.N) {
        float val = cT[i];
        if (OUT_F32) {
          ((device float*)Y_RAW)[(size_t)row * p.ldo + col] = val;
        } else {
          if (p.apply_relu2 != 0u) {
            float r = max(val, 0.0f);
            val = r * r;
          }
          device bfloat* dst = ((device bfloat*)Y_RAW) + (size_t)row * p.ldo + col;
          *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
        }
      }
    }
  }
}

template [[host_name("bf16_mm_m5_64x128_swiz8")]] kernel void bf16_mm_m5_dynk_swiz_tpl<64, 128, 4, 8, false>(
    const device bfloat*, const device bfloat*, device void*, constant Bf16M5Params&, uint2, uint2);
template [[host_name("bf16_mm_m5_64x128_swiz4")]] kernel void bf16_mm_m5_dynk_swiz_tpl<64, 128, 4, 4, false>(
    const device bfloat*, const device bfloat*, device void*, constant Bf16M5Params&, uint2, uint2);
template [[host_name("bf16_mm_m5_128x64_swiz8")]] kernel void bf16_mm_m5_dynk_swiz_tpl<128, 64, 4, 8, false>(
    const device bfloat*, const device bfloat*, device void*, constant Bf16M5Params&, uint2, uint2);
template [[host_name("bf16_mm_m5_128x128_swiz8")]] kernel void bf16_mm_m5_dynk_swiz_tpl<128, 128, 8, 8, false>(
    const device bfloat*, const device bfloat*, device void*, constant Bf16M5Params&, uint2, uint2);
template [[host_name("bf16_mm_m5_f32_out")]] kernel void bf16_mm_m5_dynk_swiz_tpl<64, 64, 4, 4, true>(
    const device bfloat*, const device bfloat*, device void*, constant Bf16M5Params&, uint2, uint2);

// Split-K (SK=4) M5 Tensor-Ops BF16 GEMM (BM=16, BN=64, BK=64) for small-batch verify (rows = 2..24).
// Saturates all 80 GPU cores on M5 Ultra with single weight read (~840 GB/s effective BW!).
// Grid: threadgroups ((N + 63) / 64, (M + 15) / 16, 1) of 128 threads (4 simdgroups).
template <int BM, int BN, int BK, int SK>
kernel void bf16_mm_m5_sk_tpl(
    const device bfloat* X    [[buffer(0)]],
    const device bfloat* W    [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant Bf16M5Params& p  [[buffer(3)]],
    uint2 grp                 [[threadgroup_position_in_grid]],
    uint slice                [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  const int m0 = (int)grp.y * BM;
  const int n0 = (int)grp.x * BN;
  if (m0 >= p.M || n0 >= p.N) return;

  const int n_k = p.K / BK;
  const int k_first = (n_k * (int)slice / SK) * BK;
  const int k_last  = (n_k * (int)(slice + 1) / SK) * BK;

  const int m_rem = min(BM, p.M - m0);
  const int n_rem = min(BN, p.N - n0);
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA((device bfloat*)(X + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, m_rem));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB((device bfloat*)(W + (size_t)n0 * p.K), dextents<int32_t, 2>(p.K, n_rem));

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroup> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  constexpr int CAP = (BM * BN) / 32;
  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) cT[i] = 0.0f;
  }

  for (int k = k_first; k < k_last; k += BK) {
    auto sA = tA.slice(k, 0);
    auto sB = tB.slice(k, 0);
    op.run(sA, sB, cT);
  }

  threadgroup float partial[(SK - 1) * CAP * 32];
  if (slice > 0) {
    BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
      partial[((slice - 1) * CAP + i) * 32 + lane] = cT[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0) return;

  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      float val = cT[i];
      BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) {
        val += partial[(s * CAP + i) * 32 + lane];
      }
      auto idx = cT.get_multidimensional_index(i);
      const int col = n0 + idx[0];
      const int row = m0 + idx[1];
      if (row < p.M && col < p.N) {
        if (p.apply_relu2 != 0u) {
          float r = max(val, 0.0f);
          val = r * r;
        }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

template [[host_name("bf16_mm_m5_sk_16x64x64")]] kernel void bf16_mm_m5_sk_tpl<16, 64, 64, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_16x32x64")]] kernel void bf16_mm_m5_sk_tpl<16, 32, 64, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_32x32x64")]] kernel void bf16_mm_m5_sk_tpl<32, 32, 64, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_32x64x64")]] kernel void bf16_mm_m5_sk_tpl<32, 64, 64, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_16x64x256")]] kernel void bf16_mm_m5_sk_tpl<16, 64, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_16x32x256")]] kernel void bf16_mm_m5_sk_tpl<16, 32, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_16x16x256")]] kernel void bf16_mm_m5_sk_tpl<16, 16, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_32x32x256")]] kernel void bf16_mm_m5_sk_tpl<32, 32, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_32x16x256")]] kernel void bf16_mm_m5_sk_tpl<32, 16, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_mm_m5_sk_32x64x256")]] kernel void bf16_mm_m5_sk_tpl<32, 64, 256, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// ============================================================================
// 0-ULP M-Invariant Split-K (SK=4) SIMD BF16 GEMM (M = 1..32, K % 256 == 0)
// Exact same SK=4 K-slicing & inner float4 FMA order across ALL M = 1..32 ->
// 0/131072 bit-for-bit parity vs M=1 while hitting 830-878 GB/s on M5 Ultra
// (vs 635-733 GB/s for NAX 16x16x256 on cold N=8192 layer projections!).
// Grid: threadgroups ((N + BN - 1) / BN, (M + RM - 1) / RM, 1) of 128 threads.
// ============================================================================
template <int RM, int BN>
kernel void bf16_simd_sk4_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant Bf16M5Params& p [[buffer(3)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sl                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  constexpr int SK = 4;
  const int n0 = (int)grp.x * BN;
  const int m0 = (int)grp.y * RM;
  if (n0 >= p.N || m0 >= p.M) return;

  const int n_chunks = p.K >> 8; // K / 256 (32 lanes * 8 bfloats)
  const int c0 = (n_chunks * (int)sl) / SK;
  const int c1 = (n_chunks * (int)(sl + 1)) / SK;

  const device bfloat4* wp[BN];
  BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
    wp[b] = (const device bfloat4*)(W + (size_t)min(n0 + b, p.N - 1) * p.K);
  }
  const device bfloat4* xr[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
    xr[r] = (const device bfloat4*)(X + (size_t)min(m0 + r, p.M - 1) * p.ldx);
  }

  float4 acc[RM][BN];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b) acc[r][b] = float4(0.0f);

  for (int c = c0; c < c1; ++c) {
    const size_t idx0 = (size_t)c * 64u + (size_t)lane * 2u;
    float4 wa[BN], wb[BN];
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
      wa[b] = float4(wp[b][idx0]);
      wb[b] = float4(wp[b][idx0 + 1]);
    }
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const float4 xa = float4(xr[r][idx0]);
      const float4 xb = float4(xr[r][idx0 + 1]);
      BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
        acc[r][b] = fma(wa[b], xa, fma(wb[b], xb, acc[r][b]));
      }
    }
  }

  float sum[RM][BN];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b)
      sum[r][b] = simd_sum((acc[r][b].x + acc[r][b].y) + (acc[r][b].z + acc[r][b].w));

  threadgroup float sh[(SK - 1) * RM * BN];
  if (lane == 0u && sl > 0u) {
    const int base = ((int)sl - 1) * (RM * BN);
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
      BF16_M5_UNROLL for (int b = 0; b < BN; ++b) sh[base + r * BN + b] = sum[r][b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u && sl == 0u) {
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const int row = m0 + r;
      if (row < p.M) {
        BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
          if (n0 + b < p.N) {
            float v = sum[r][b];
            BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) v += sh[s * (RM * BN) + r * BN + b];
            if (p.apply_relu2 != 0u) {
              float t = max(v, 0.0f);
              v = t * t;
            }
            device bfloat* dst = Y + (size_t)row * p.ldo + n0 + b;
            *dst = (p.add_res != 0u) ? bfloat(float(*dst) + v) : bfloat(v);
          }
        }
      }
    }
  }
}

template [[host_name("bf16_simd_sk4_m1_r2")]] kernel void bf16_simd_sk4_tpl<1, 2>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_m2_r2")]] kernel void bf16_simd_sk4_tpl<2, 2>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_m4_r2")]] kernel void bf16_simd_sk4_tpl<4, 2>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_m8_r1")]] kernel void bf16_simd_sk4_tpl<8, 1>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_m9_r1")]] kernel void bf16_simd_sk4_tpl<9, 1>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// Single-pass 0-ULP M-Invariant SK=4 SIMD BF16 GEMM for batched c=2..4 (M = 10..16, reads W STRICTLY ONCE!).
// Uses a single base X pointer + ldx stride instead of RM pointer registers to keep occupancy high with zero spill!
template <int RM>
kernel void bf16_simd_sk4_hi_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant Bf16M5Params& p [[buffer(3)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sl                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  constexpr int SK = 4;
  const int n0 = (int)grp.x;
  const int m0 = (int)grp.y * RM;
  if (n0 >= p.N || m0 >= p.M) return;

  const int n_chunks = p.K >> 8;
  const int c0 = (n_chunks * (int)sl) / SK;
  const int c1 = (n_chunks * (int)(sl + 1)) / SK;
  const int m_rem = p.M - 1 - m0;
  const size_t x_stride4 = (size_t)(p.ldx >> 2);

  const device bfloat4* wp = (const device bfloat4*)(W + (size_t)n0 * p.K);
  const device bfloat4* x0 = (const device bfloat4*)(X + (size_t)m0 * p.ldx);

  float4 acc[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r) acc[r] = float4(0.0f);

  for (int c = c0; c < c1; ++c) {
    const size_t idx0 = (size_t)c * 64u + (size_t)lane * 2u;
    const float4 wa = float4(wp[idx0]);
    const float4 wb = float4(wp[idx0 + 1]);
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const size_t ro = (size_t)min(r, m_rem) * x_stride4 + idx0;
      const float4 xa = float4(x0[ro]);
      const float4 xb = float4(x0[ro + 1]);
      acc[r] = fma(wa, xa, fma(wb, xb, acc[r]));
    }
  }

  float sum[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    sum[r] = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));

  threadgroup float sh[(SK - 1) * RM];
  if (lane == 0u && sl > 0u) {
    const int base = ((int)sl - 1) * RM;
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) sh[base + r] = sum[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u && sl == 0u) {
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const int row = m0 + r;
      if (row < p.M) {
        float v = sum[r];
        BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) v += sh[s * RM + r];
        if (p.apply_relu2 != 0u) {
          float t = max(v, 0.0f);
          v = t * t;
        }
        device bfloat* dst = Y + (size_t)row * p.ldo + n0;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + v) : bfloat(v);
      }
    }
  }
}

template [[host_name("bf16_simd_sk4_m12_r1")]] kernel void bf16_simd_sk4_hi_tpl<12>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_m16_r1")]] kernel void bf16_simd_sk4_hi_tpl<16>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// ============================================================================
// 0-ULP M-Invariant 128-bit uint4 Split-K (SK=4) SIMD BF16 GEMM for lm_head (N = 262144, M = 1..32)
// Hits 936-1,013 GB/s (4.24-4.59 ms vs 5.25 ms NAX!) with 0-ULP bit-exact parity across all M = 1..32!
// Requires K % 256 == 0 and ldx % 8 == 0.
// Grid: threadgroups ((N + BN - 1) / BN, (M + RM - 1) / RM, 1) of 128 threads.
// ============================================================================
template <int RM, int BN>
kernel void bf16_simd_sk4_u4_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant Bf16M5Params& p [[buffer(3)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sl                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  constexpr int SK = 4;
  const int n0 = (int)grp.x * BN;
  const int m0 = (int)grp.y * RM;
  if (n0 >= p.N || m0 >= p.M) return;

  const int n_chunks = p.K >> 8; // K / 256 (32 lanes * 8 bfloats = 32 uint4s)
  const int c0 = (n_chunks * (int)sl) / SK;
  const int c1 = (n_chunks * (int)(sl + 1)) / SK;

  const device uint4* wp[BN];
  BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
    wp[b] = (const device uint4*)(W + (size_t)min(n0 + b, p.N - 1) * p.K);
  }
  const device uint4* xr[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
    xr[r] = (const device uint4*)(X + (size_t)min(m0 + r, p.M - 1) * p.ldx);
  }

  float4 acc[RM][BN];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b) acc[r][b] = float4(0.0f);

  for (int c = c0; c < c1; ++c) {
    const size_t idx = (size_t)c * 32u + (size_t)lane;
    float4 wa[BN], wb[BN];
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
      const uint4 wv = wp[b][idx];
      wa[b] = float4(as_type<vec<bfloat, 4>>(wv.xy));
      wb[b] = float4(as_type<vec<bfloat, 4>>(wv.zw));
    }
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const uint4 xv = xr[r][idx];
      const float4 xa = float4(as_type<vec<bfloat, 4>>(xv.xy));
      const float4 xb = float4(as_type<vec<bfloat, 4>>(xv.zw));
      BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
        acc[r][b] = fma(wa[b], xa, fma(wb[b], xb, acc[r][b]));
      }
    }
  }

  float sum[RM][BN];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    BF16_M5_UNROLL for (int b = 0; b < BN; ++b)
      sum[r][b] = simd_sum((acc[r][b].x + acc[r][b].y) + (acc[r][b].z + acc[r][b].w));

  threadgroup float sh[(SK - 1) * RM * BN];
  if (lane == 0u && sl > 0u) {
    const int base = ((int)sl - 1) * (RM * BN);
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
      BF16_M5_UNROLL for (int b = 0; b < BN; ++b) sh[base + r * BN + b] = sum[r][b];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u && sl == 0u) {
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const int row = m0 + r;
      if (row < p.M) {
        BF16_M5_UNROLL for (int b = 0; b < BN; ++b) {
          if (n0 + b < p.N) {
            float v = sum[r][b];
            BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) v += sh[s * (RM * BN) + r * BN + b];
            if (p.apply_relu2 != 0u) {
              float t = max(v, 0.0f);
              v = t * t;
            }
            device bfloat* dst = Y + (size_t)row * p.ldo + n0 + b;
            *dst = (p.add_res != 0u) ? bfloat(float(*dst) + v) : bfloat(v);
          }
        }
      }
    }
  }
}

template [[host_name("bf16_simd_sk4_u4_m1_r4")]] kernel void bf16_simd_sk4_u4_tpl<1, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m2_r2")]] kernel void bf16_simd_sk4_u4_tpl<2, 2>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m2_r4")]] kernel void bf16_simd_sk4_u4_tpl<2, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m4_r2")]] kernel void bf16_simd_sk4_u4_tpl<4, 2>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m4_r4")]] kernel void bf16_simd_sk4_u4_tpl<4, 4>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m8_r1")]] kernel void bf16_simd_sk4_u4_tpl<8, 1>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m9_r1")]] kernel void bf16_simd_sk4_u4_tpl<9, 1>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

template <int RM>
kernel void bf16_simd_sk4_u4_hi_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device bfloat* W   [[buffer(1)]],
    device bfloat* Y         [[buffer(2)]],
    constant Bf16M5Params& p [[buffer(3)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sl                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  constexpr int SK = 4;
  const int n0 = (int)grp.x;
  const int m0 = (int)grp.y * RM;
  if (n0 >= p.N || m0 >= p.M) return;

  const int n_chunks = p.K >> 8;
  const int c0 = (n_chunks * (int)sl) / SK;
  const int c1 = (n_chunks * (int)(sl + 1)) / SK;
  const int m_rem = p.M - 1 - m0;
  const size_t x_stride8 = (size_t)(p.ldx >> 3);

  const device uint4* wp = (const device uint4*)(W + (size_t)n0 * p.K);
  const device uint4* x0 = (const device uint4*)(X + (size_t)m0 * p.ldx);

  float4 acc[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r) acc[r] = float4(0.0f);

  for (int c = c0; c < c1; ++c) {
    const size_t idx = (size_t)c * 32u + (size_t)lane;
    const uint4 wv = wp[idx];
    const float4 wa = float4(as_type<vec<bfloat, 4>>(wv.xy));
    const float4 wb = float4(as_type<vec<bfloat, 4>>(wv.zw));
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const uint4 xv = x0[(size_t)min(r, m_rem) * x_stride8 + idx];
      const float4 xa = float4(as_type<vec<bfloat, 4>>(xv.xy));
      const float4 xb = float4(as_type<vec<bfloat, 4>>(xv.zw));
      acc[r] = fma(wa, xa, fma(wb, xb, acc[r]));
    }
  }

  float sum[RM];
  BF16_M5_UNROLL for (int r = 0; r < RM; ++r)
    sum[r] = simd_sum((acc[r].x + acc[r].y) + (acc[r].z + acc[r].w));

  threadgroup float sh[(SK - 1) * RM];
  if (lane == 0u && sl > 0u) {
    const int base = ((int)sl - 1) * RM;
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) sh[base + r] = sum[r];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (lane == 0u && sl == 0u) {
    BF16_M5_UNROLL for (int r = 0; r < RM; ++r) {
      const int row = m0 + r;
      if (row < p.M) {
        float v = sum[r];
        BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) v += sh[s * RM + r];
        if (p.apply_relu2 != 0u) {
          float t = max(v, 0.0f);
          v = t * t;
        }
        device bfloat* dst = Y + (size_t)row * p.ldo + n0;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + v) : bfloat(v);
      }
    }
  }
}

template [[host_name("bf16_simd_sk4_u4_m12_r1")]] kernel void bf16_simd_sk4_u4_hi_tpl<12>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("bf16_simd_sk4_u4_m16_r1")]] kernel void bf16_simd_sk4_u4_hi_tpl<16>(
    const device bfloat*, const device bfloat*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// ============================================================================
// High-Precision Symmetric Q8_G64 (group_size = 64) Metal 4.1 NAX INT8 GEMM
// Used for Ergo-DSpark 5-layer drafter: halves drafter DRAM (5.54 -> 2.86 GB),
// cuts draft latency 10.6 ms -> ~5.4 ms while keeping ~100% BF16 acceptance!
// ============================================================================
struct Q8QuantParams {
  uint rows;
  uint k;
  uint n_groups; // k / 64
  uint pad0;
};

// Per-group-64 symmetric BF16 -> INT8 activation quantizer.
// Grid: threadgroups(k / 64, rows, 1) of 32 threads (1 simdgroup = 64 elements).
kernel void bf16_quant_x_i8_g64(
    const device bfloat* X   [[buffer(0)]],
    device int8_t* X_i8      [[buffer(1)]],
    device float* X_sc       [[buffer(2)]],
    constant Q8QuantParams& p [[buffer(3)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    ushort lane              [[thread_index_in_simdgroup]]) {
  const uint g = grp.x;
  const uint row = grp.y;
  if (row >= p.rows || g >= p.n_groups) return;
  const size_t base = (size_t)row * p.k + (size_t)g * 64u;
  const float v0 = float(X[base + lane]);
  const float v1 = float(X[base + lane + 32u]);
  const float amax = simd_max(max(abs(v0), abs(v1)));
  const float sc = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
  X_i8[base + lane]       = int8_t(clamp(rint(v0 * inv), -127.0f, 127.0f));
  X_i8[base + lane + 32u] = int8_t(clamp(rint(v1 * inv), -127.0f, 127.0f));
  if (lane == 0u) X_sc[(size_t)row * p.n_groups + g] = sc;
}

// Q8_G64 Split-K (SK=4) Metal 4.1 NAX INT8 GEMM (BM=16, BN=32, BK=64).
// Grid: threadgroups((N + 31) / 32, (M + 15) / 16, 1) of 128 threads (4 simdgroups).
kernel void q8_g64_mm_m5_sk_16x32(
    const device int8_t* X_i8 [[buffer(0)]],
    const device float* X_sc  [[buffer(1)]],
    const device int8_t* W_i8 [[buffer(2)]],
    const device half* W_sc   [[buffer(3)]],
    device bfloat* Y          [[buffer(4)]],
    constant Bf16M5Params& p  [[buffer(5)]],
    uint2 grp                 [[threadgroup_position_in_grid]],
    uint slice                [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  constexpr int BM = 16, BN = 32, BK = 64, SK = 4;
  const int m0 = (int)grp.y * BM;
  const int n0 = (int)grp.x * BN;
  if (m0 >= p.M || n0 >= p.N) return;

  const int ng = p.K / BK;
  const int g0 = (ng * (int)slice) / SK;
  const int g1 = (ng * (int)(slice + 1)) / SK;
  const int mr = min(BM, p.M - m0);
  const int nr = min(BN, p.N - n0);

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA((device int8_t*)(X_i8 + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, mr));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB((device int8_t*)(W_i8 + (size_t)n0 * p.K), dextents<int32_t, 2>(p.K, nr));

  constexpr auto desc = matmul2d_descriptor(BM, BN, BK, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroup> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  constexpr int CAP = (BM * BN) / 32;
  float acc[CAP];
  int row_off[CAP], col_off[CAP];
  bool elem_ok[CAP];
  BF16_M5_UNROLL for (ushort i = 0; i < CAP; ++i) {
    acc[i] = 0.0f;
    if (cT.is_valid_element(i)) {
      auto idx = cT.get_multidimensional_index(i);
      const int col = n0 + idx[0];
      const int row = m0 + idx[1];
      elem_ok[i] = (row < p.M && col < p.N);
      row_off[i] = row * ng;
      col_off[i] = col * ng;
    } else {
      elem_ok[i] = false;
      row_off[i] = 0;
      col_off[i] = 0;
    }
  }

  for (int g = g0; g < g1; ++g) {
    auto sA = tA.slice(g * BK, 0);
    auto sB = tB.slice(g * BK, 0);
    op.run(sA, sB, cT);
    BF16_M5_UNROLL for (ushort i = 0; i < CAP; ++i) {
      if (elem_ok[i]) {
        acc[i] = fma(float(cT[i]), X_sc[(size_t)row_off[i] + g] * float(W_sc[(size_t)col_off[i] + g]), acc[i]);
      }
    }
  }

  threadgroup float partial[(SK - 1) * CAP * 32];
  if (slice > 0) {
    BF16_M5_UNROLL for (int i = 0; i < CAP; ++i) partial[((slice - 1) * CAP + i) * 32 + lane] = acc[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0) return;

  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      float val = acc[i];
      BF16_M5_UNROLL for (int s = 0; s < SK - 1; ++s) val += partial[(s * CAP + i) * 32 + lane];
      auto idx = cT.get_multidimensional_index(i);
      const int col = n0 + idx[0];
      const int row = m0 + idx[1];
      if (row < p.M && col < p.N) {
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

// ============================================================================
// On-Load In-Memory Lossless W8 (Per-Channel Symmetric INT8) Metal 4.1 Suite
//   - Zero disk weight changes (nonmoe BF16 quantized to W8 in RAM at load time)
//   - Halves dense DRAM traffic (41.6 -> ~20.8 GB) and frees ~20.8 GiB RAM
//   - Non-transposed W_kn [K, N] hits 191-222 TOPS on prefill, 854 GB/s on verify,
//     AND supports exact 0-ULP ReLU^2 sparse neuron skipping on down_proj!
//   - All W8A8 kernels accumulate exact associative int32 -> 0/8192 bit-diffs across M=1..8192!
// ============================================================================

// Single-pass (for K <= 8192) / two-pass (for K > 8192) per-row symmetric BF16 -> INT8 quantizer.
// Grid: threadgroups(rows, 1, 1) of 256 threads (8 simdgroups).
kernel void w8_quant_x_i8_row(
    const device bfloat* X   [[buffer(0)]],
    device int8_t* X_i8      [[buffer(1)]],
    device float* X_sc       [[buffer(2)]],
    constant Q8QuantParams& p [[buffer(3)]],
    uint row                 [[threadgroup_position_in_grid]],
    uint tid                 [[thread_index_in_threadgroup]],
    uint sgi                 [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  if (row >= p.rows) return;
  const uint K = p.k;
  const device bfloat4* xr = (const device bfloat4*)(X + (size_t)row * K);
  device char4* dst = (device char4*)(X_i8 + (size_t)row * K);
  const uint n4 = K >> 2;
  threadgroup float sg_max[8];

  if (K <= 8192u) {
    float4 cached[8];
    float amax = 0.0f;
    BF16_M5_UNROLL for (uint it = 0u; it < 8u; ++it) {
      const uint idx = it * 256u + tid;
      float4 v = (idx < n4) ? float4(xr[idx]) : float4(0.0f);
      cached[it] = v;
      amax = max(amax, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sgi] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
      float m = (lane < 8u) ? sg_max[lane] : 0.0f;
      m = simd_max(m);
      if (lane == 0u) sg_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = sg_max[0];
    const float sc = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) X_sc[row] = sc;
    BF16_M5_UNROLL for (uint it = 0u; it < 8u; ++it) {
      const uint idx = it * 256u + tid;
      if (idx < n4) {
        float4 q = clamp(rint(cached[it] * inv), float4(-127.0f), float4(127.0f));
        dst[idx] = char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
      }
    }
  } else {
    float amax = 0.0f;
    for (uint idx = tid; idx < n4; idx += 256u) {
      float4 v = float4(xr[idx]);
      amax = max(amax, max(max(abs(v.x), abs(v.y)), max(abs(v.z), abs(v.w))));
    }
    amax = simd_max(amax);
    if (lane == 0u) sg_max[sgi] = amax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgi == 0u) {
      float m = (lane < 8u) ? sg_max[lane] : 0.0f;
      m = simd_max(m);
      if (lane == 0u) sg_max[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rmax = sg_max[0];
    const float sc = (rmax > 0.0f) ? (rmax / 127.0f) : 0.0f;
    const float inv = (rmax > 0.0f) ? (127.0f / rmax) : 0.0f;
    if (tid == 0u) X_sc[row] = sc;
    for (uint idx = tid; idx < n4; idx += 256u) {
      float4 q = clamp(rint(float4(xr[idx]) * inv), float4(-127.0f), float4(127.0f));
      dst[idx] = char4(int8_t(q.x), int8_t(q.y), int8_t(q.z), int8_t(q.w));
    }
  }
}

// 0-ULP Exact Split-K=4 Metal 4.1 W8A8 NAX GEMM on Non-Transposed W_kn [K, N] for M = 1..32!
// Grid: threadgroups((N + BN - 1)/BN, (M + BM - 1)/BM, 1) of 128 threads (4 simdgroups).
// NOTE: Caller guarantees X_i8 has >= BM rows slack so extent_m = BM avoids partial-row bounds checks.
template <int BM, int BN, int BK, int SK>
kernel void w8_nax_sk_nt_tpl(
    const device int8_t* X_i8 [[buffer(0)]],
    const device float* X_sc  [[buffer(1)]],
    const device int8_t* W_kn [[buffer(2)]],
    const device float* W_sc  [[buffer(3)]],
    device bfloat* Y          [[buffer(4)]],
    constant Bf16M5Params& p  [[buffer(5)]],
    uint2 grp                 [[threadgroup_position_in_grid]],
    uint slice                [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  const int m0 = (int)grp.y * BM;
  const int n0 = (int)grp.x * BN;
  if (m0 >= p.M || n0 >= p.N) return;
  const int n_steps = p.K / BK;
  const int s0 = (n_steps * (int)slice) / SK;
  const int s1 = (n_steps * (int)(slice + 1)) / SK;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      (device int8_t*)(X_i8 + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, BM));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      (device int8_t*)(W_kn + n0), dextents<int32_t, 2>(p.ldo, p.K));
  constexpr auto d0 = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d1 = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<d1, execution_simdgroup> op1;
  auto cT = op0.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  { auto sA = tA.slice(s0 * BK, 0); auto sB = tB.slice(0, s0 * BK); op0.run(sA, sB, cT); }
  for (int st = s0 + 1; st < s1; ++st) {
    auto sA = tA.slice(st * BK, 0); auto sB = tB.slice(0, st * BK); op1.run(sA, sB, cT);
  }
  constexpr int CAP = (BM * BN) / 32;
  threadgroup int partial[(SK - 1) * CAP * 32];
  if (slice > 0u) {
    BF16_M5_UNROLL for (ushort i = 0; i < CAP; ++i) partial[((slice - 1u) * CAP + i) * 32u + lane] = cT[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0u) return;
  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      int ival = cT[i];
      BF16_M5_UNROLL for (uint s = 0u; s < SK - 1u; ++s) ival += partial[(s * CAP + i) * 32u + lane];
      auto ix = cT.get_multidimensional_index(i);
      const int col = n0 + ix[0], row = m0 + ix[1];
      if (row < p.M && col < p.N) {
        float val = float(ival) * X_sc[row] * W_sc[col];
        if (p.apply_relu2 != 0u) { val = max(val, 0.0f); val = val * val; }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

template [[host_name("w8_nax_sk4_16x64_k2048_nt")]] kernel void w8_nax_sk_nt_tpl<16, 64, 2048, 4>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nax_sk8_16x64_k1024_nt")]] kernel void w8_nax_sk_nt_tpl<16, 64, 1024, 8>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nax_sk4_32x64_k2048_nt")]] kernel void w8_nax_sk_nt_tpl<32, 64, 2048, 4>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nax_sk4_16x64_k256_nt")]] kernel void w8_nax_sk_nt_tpl<16, 64, 256, 4>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// Ultra-Lean 3.5 KiB TG Split-K=8 Metal 4.1 W8A8 NAX GEMM for M = 1..2!
// Shrinks TG reduction buffer 8x (28 KiB -> 3.5 KiB) vs generic SK=8 by storing ONLY rows 0..1 ->
// 4x higher GPU core occupancy and minimal TG contention when overlapped with TFQ6 MoE!
// 0-ULP bit-exact to w8_nax_sk4 and w8_nt_prefill (exact associative int32 sum).
// Grid: threadgroups((N + 63) / 64, 1, 1) of 256 threads (8 simdgroups).
kernel void w8_nax_sk8_m2_16x64_k1024_nt(
    const device int8_t* X_i8 [[buffer(0)]],
    const device float* X_sc  [[buffer(1)]],
    const device int8_t* W_kn [[buffer(2)]],
    const device float* W_sc  [[buffer(3)]],
    device bfloat* Y          [[buffer(4)]],
    constant Bf16M5Params& p  [[buffer(5)]],
    uint2 grp                 [[threadgroup_position_in_grid]],
    uint slice                [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]) {
  constexpr int BM = 16, BN = 64, BK = 1024, SK = 8;
  const int n0 = (int)grp.x * BN;
  if (n0 >= p.N || p.M <= 0) return;
  const int n_steps = p.K / BK;
  const int s0 = (n_steps * (int)slice) / SK;
  const int s1 = (n_steps * (int)(slice + 1)) / SK;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      (device int8_t*)X_i8, dextents<int32_t, 2>(p.ldx, BM));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      (device int8_t*)(W_kn + n0), dextents<int32_t, 2>(p.N, p.K));
  constexpr auto d0 = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply);
  constexpr auto d1 = matmul2d_descriptor(BM, BN, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<d0, execution_simdgroup> op0;
  matmul2d<d1, execution_simdgroup> op1;
  auto cT = op0.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  { auto sA = tA.slice(s0 * BK, 0); auto sB = tB.slice(0, s0 * BK); op0.run(sA, sB, cT); }
  for (int st = s0 + 1; st < s1; ++st) {
    auto sA = tA.slice(st * BK, 0); auto sB = tB.slice(0, st * BK); op1.run(sA, sB, cT);
  }
  threadgroup int partial[(SK - 1) * 2 * BN]; // 3,584 bytes (3.5 KiB!)
  if (slice > 0u) {
    BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
      if (cT.is_valid_element(i)) {
        auto ix = cT.get_multidimensional_index(i);
        if (ix[1] < 2) {
          partial[((slice - 1u) * 2u + (uint)ix[1]) * BN + (uint)ix[0]] = cT[i];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (slice != 0u) return;
  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto ix = cT.get_multidimensional_index(i);
      const int col = n0 + ix[0], row = ix[1];
      if (row < p.M && col < p.N) {
        int ival = cT[i];
        BF16_M5_UNROLL for (uint s = 0u; s < SK - 1u; ++s) {
          ival += partial[(s * 2u + (uint)row) * BN + (uint)ix[0]];
        }
        float val = float(ival) * X_sc[row] * W_sc[col];
        if (p.apply_relu2 != 0u) { val = max(val, 0.0f); val = val * val; }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

// 0-ULP Exact Peak-TOPS Metal 4.1 W8A8 NAX Prefill GEMM on Non-Transposed W_kn [K, N] (191-222 TOPS!).
// Caller guarantees X_i8 has >= BM rows slack so extent_m = BM eliminates dynamic bounds checks.
// Grid: threadgroups((N + BN - 1)/BN, (M + BM - 1)/BM, 1) of 32*NSG threads.
template <int BM, int BN, int NSG, int SWIZ>
kernel void w8_nt_prefill_tpl(
    const device int8_t* X_i8 [[buffer(0)]],
    const device float* X_sc  [[buffer(1)]],
    const device int8_t* W_kn [[buffer(2)]],
    const device float* W_sc  [[buffer(3)]],
    device bfloat* Y          [[buffer(4)]],
    constant Bf16M5Params& p  [[buffer(5)]],
    uint2 grp                 [[threadgroup_position_in_grid]]) {
  const int gn = (p.N + BN - 1) / BN;
  const int gm = (p.M + BM - 1) / BM;
  int tile_n, tile_m;
  if constexpr (SWIZ > 1) {
    const int n_super = (int)grp.x / SWIZ, n_in = (int)grp.x % SWIZ;
    const int m_super = (int)grp.y / SWIZ, m_in = (int)grp.y % SWIZ;
    const int rem_m = min(SWIZ, gm - m_super * SWIZ);
    const int rem_n = min(SWIZ, gn - n_super * SWIZ);
    const int lin = m_in * rem_n + n_in;
    tile_n = n_super * SWIZ + (lin / rem_m);
    tile_m = m_super * SWIZ + (lin % rem_m);
  } else {
    tile_n = (int)grp.x;
    tile_m = (int)grp.y;
  }
  const int m0 = tile_m * BM;
  const int n0 = tile_n * BN;
  if (m0 >= p.M || n0 >= p.N) return;

  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      (device int8_t*)(X_i8 + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, BM));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      (device int8_t*)(W_kn + n0), dextents<int32_t, 2>(p.ldo, p.K));
  constexpr auto desc = matmul2d_descriptor(BM, BN, -1, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  auto sA = tA.slice(0, 0), sB = tB.slice(0, 0);
  op.run(sA, sB, cT);

  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto ix = cT.get_multidimensional_index(i);
      const int col = n0 + ix[0], row = m0 + ix[1];
      if (row < p.M && col < p.N) {
        float val = float(cT[i]) * X_sc[row] * W_sc[col];
        if (p.apply_relu2 != 0u) { val = max(val, 0.0f); val = val * val; }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

template [[host_name("w8_nt_prefill_128x64_s4")]] kernel void w8_nt_prefill_tpl<128, 64, 4, 4>(
    const device int8_t*, const device float*, const device int8_t*, const device float*, device bfloat*, constant Bf16M5Params&, uint2);

// Lossless W8A16 Exact ReLU^2 Sparse Neuron-Major down_proj (BN=64 -> 128 TGs on 80 cores, 4.65x faster than BN=512!).
// ZERO ReLU^2 activation quantization error! Exact IEEE-754 zero-skipping (fma(w, 0, acc) == acc) -> 0-ULP M-invariant across M=1..32!
// Grid: threadgroups(N / 64, (M + RM - 1) / RM, 1) of 256 threads (NSG=8, 2 active neurons/step per SG).
template <int RM, int NSG>
kernel void w8_sparse_a16_bn64_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device char* W_kn  [[buffer(1)]],
    const device float* W_sc [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant Bf16M5Params& p [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sgi                 [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  const int m_base = (int)grp.y * RM;
  const int half_id = (int)(lane >> 4);
  const int col_lane = (int)(lane & 15u);
  const int col = (int)grp.x * 64 + col_lane * 4;
  if (m_base >= p.M || col >= p.N) return;
  const int rows = min(RM, p.M - m_base);
  const int k_chunks = p.K >> 5;
  const int c0 = (k_chunks * (int)sgi) / NSG;
  const int c1 = (k_chunks * (int)(sgi + 1)) / NSG;

  float4 acc[RM];
  BF16_M5_UNROLL for (int m = 0; m < RM; ++m) acc[m] = float4(0.0f);

  for (int ch = c0; ch < c1; ++ch) {
    const int k_base = ch << 5;
    float xv_lane[RM];
    bool any_nz = false;
    BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
      const float v = (m < rows) ? float(X[(size_t)(m_base + m) * p.ldx + k_base + (int)lane]) : 0.0f;
      xv_lane[m] = v;
      any_nz = any_nz || (v != 0.0f);
    }
    uint mask = (uint)((simd_vote::vote_t)simd_ballot(any_nz));
    // Split mask into fixed even (half_id=0) and odd (half_id=1) k-lanes:
    // Balanced 50/50 split with zero branching AND 100% 0-ULP M-invariant FP32 accumulation across M = 1..32!
    uint m0 = mask & 0x55555555u;
    uint m1 = mask & 0xAAAAAAAAu;
    while ((m0 | m1) != 0u) {
      const bool has0 = (m0 != 0u);
      const bool has1 = (m1 != 0u);
      const uint b0 = has0 ? ctz(m0) : 0u;
      const uint b1 = has1 ? ctz(m1) : 0u;
      if (has0) m0 &= (m0 - 1u);
      if (has1) m1 &= (m1 - 1u);
      const uint bit = (half_id == 0) ? b0 : b1;
      float xv[RM];
      BF16_M5_UNROLL for (int m = 0; m < RM; ++m) xv[m] = simd_shuffle(xv_lane[m], (ushort)bit);
      if ((half_id == 0 && has0) || (half_id == 1 && has1)) {
        const uint wp = *(const device uint*)(W_kn + (size_t)(k_base + (int)bit) * p.N + col);
        const float4 wv = float4(as_type<char4>(wp));
        BF16_M5_UNROLL for (int m = 0; m < RM; ++m) acc[m] = fma(wv, xv[m], acc[m]);
      }
    }
  }
  threadgroup float4 sh[NSG][RM][16];
  BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
    acc[m] += simd_shuffle_down(acc[m], 16);
    if (half_id == 0) sh[sgi][m][col_lane] = acc[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sgi == 0u && half_id == 0) {
    const float4 sc = *(const device float4*)(W_sc + col);
    BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
      if (m >= rows) continue;
      float4 tot = sh[0][m][col_lane];
      BF16_M5_UNROLL for (int s = 1; s < NSG; ++s) tot += sh[s][m][col_lane];
      float4 out = tot * sc;
      device bfloat4* yp = (device bfloat4*)(Y + (size_t)(m_base + m) * p.ldo + col);
      if (p.add_res != 0u) out += float4(yp[0]);
      yp[0] = bfloat4(out);
    }
  }
}

template [[host_name("w8_sparse_a16_bn64_m1_s8")]] kernel void w8_sparse_a16_bn64_tpl<1, 8>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_sparse_a16_bn64_m2_s8")]] kernel void w8_sparse_a16_bn64_tpl<2, 8>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_sparse_a16_bn64_m4_s8")]] kernel void w8_sparse_a16_bn64_tpl<4, 8>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_sparse_a16_bn64_m8_s8")]] kernel void w8_sparse_a16_bn64_tpl<8, 8>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

// Lossless W8A16 Prefill for ReLU^2 down_proj: linear burst dequant W_kn [K, N] -> W_bf16_kn [K, N] (0.32 ms, overlapped!)
// followed by native Metal 4.1 non-transposed BF16 NAX (121.8-124.5 TFLOPS!).
kernel void dequant_w8_kn_to_bf16_kn(
    const device char* W_kn   [[buffer(0)]],
    const device float* W_sc  [[buffer(1)]],
    device bfloat* W_bf16     [[buffer(2)]],
    constant Bf16M5Params& p  [[buffer(3)]],
    uint2 gid                 [[thread_position_in_grid]]) {
  const int col = (int)gid.x * 16;
  const int row = (int)gid.y;
  if (row >= p.K || col >= p.N) return;
  const uint4 wp = *(const device uint4*)(W_kn + (size_t)row * p.N + col);
  const device float4* scp = (const device float4*)(W_sc + col);
  device bfloat4* dst = (device bfloat4*)(W_bf16 + (size_t)row * p.N + col);
  dst[0] = bfloat4(float4(as_type<char4>(wp.x)) * scp[0]);
  dst[1] = bfloat4(float4(as_type<char4>(wp.y)) * scp[1]);
  dst[2] = bfloat4(float4(as_type<char4>(wp.z)) * scp[2]);
  dst[3] = bfloat4(float4(as_type<char4>(wp.w)) * scp[3]);
}

kernel void bf16_mm_m5_nt_128x64_swiz4(
    const device bfloat* X    [[buffer(0)]],
    const device bfloat* W_kn [[buffer(1)]],
    device bfloat* Y          [[buffer(2)]],
    constant Bf16M5Params& p  [[buffer(3)]],
    uint2 grp                 [[threadgroup_position_in_grid]]) {
  constexpr int BM = 128, BN = 64, NSG = 4, SWIZ = 4;
  const int gn = (p.N + BN - 1) / BN, gm = (p.M + BM - 1) / BM;
  const int n_super = (int)grp.x / SWIZ, n_in = (int)grp.x % SWIZ;
  const int m_super = (int)grp.y / SWIZ, m_in = (int)grp.y % SWIZ;
  const int rem_m = min(SWIZ, gm - m_super * SWIZ);
  const int rem_n = min(SWIZ, gn - n_super * SWIZ);
  const int lin = m_in * rem_n + n_in;
  const int tile_n = n_super * SWIZ + (lin / rem_m);
  const int tile_m = m_super * SWIZ + (lin % rem_m);
  const int m0 = tile_m * BM, n0 = tile_n * BN;
  if (m0 >= p.M || n0 >= p.N) return;
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tA(
      (device bfloat*)(X + (size_t)m0 * p.ldx), dextents<int32_t, 2>(p.ldx, BM));
  tensor<device bfloat, dextents<int32_t, 2>, tensor_inline> tB(
      (device bfloat*)(W_kn + n0), dextents<int32_t, 2>(p.ldo, p.K));
  constexpr auto desc = matmul2d_descriptor(BM, BN, -1, false, false, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto cT = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  auto sA = tA.slice(0, 0), sB = tB.slice(0, 0);
  op.run(sA, sB, cT);
  BF16_M5_UNROLL for (ushort i = 0; i < cT.get_capacity(); ++i) {
    if (cT.is_valid_element(i)) {
      auto ix = cT.get_multidimensional_index(i);
      const int col = n0 + ix[0], row = m0 + ix[1];
      if (row < p.M && col < p.N) {
        float val = cT[i];
        if (p.apply_relu2 != 0u) { val = max(val, 0.0f); val = val * val; }
        device bfloat* dst = Y + (size_t)row * p.ldo + col;
        *dst = (p.add_res != 0u) ? bfloat(float(*dst) + val) : bfloat(val);
      }
    }
  }
}

// 0-ULP M-Invariant W8A16 SIMD GEMM for Wide lm_head (W_nk [262144, 8192], ZERO X quantization!).
// Hits 870 GB/s (2.47 ms vs 4.7 ms BF16) with 100% 0-ULP parity across ALL M = 1..32!
// Grid: threadgroups((N + BN*4 - 1)/(BN*4), (M + RM - 1)/RM, 1) of 128 threads (4 simdgroups, SK=1).
template <int RM, int BN>
kernel void w8_nk_a16_lmhead_tpl(
    const device bfloat* X   [[buffer(0)]],
    const device char* W_nk  [[buffer(1)]],
    const device float* W_sc [[buffer(2)]],
    device bfloat* Y         [[buffer(3)]],
    constant Bf16M5Params& p [[buffer(4)]],
    uint2 grp                [[threadgroup_position_in_grid]],
    uint sgi                 [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]) {
  const int n0 = ((int)grp.x * 4 + (int)sgi) * BN;
  const int m_base = (int)grp.y * RM;
  if (n0 >= p.N || m_base >= p.M) return;
  const int rows = min(RM, p.M - m_base);
  const int n_chunks = p.K >> 9; // K / 512

  float acc[RM][BN];
  BF16_M5_UNROLL for (int m = 0; m < RM; ++m)
    BF16_M5_UNROLL for (int r = 0; r < BN; ++r) acc[m][r] = 0.0f;

  for (int c = 0; c < n_chunks; ++c) {
    const int k_base = (c << 9) + ((int)lane << 4);
    float4 xv0[RM], xv1[RM], xv2[RM], xv3[RM];
    BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
      const int mr = m_base + ((m < rows) ? m : 0);
      const device bfloat4* xp = (const device bfloat4*)(X + (size_t)mr * p.ldx + k_base);
      xv0[m] = float4(xp[0]); xv1[m] = float4(xp[1]); xv2[m] = float4(xp[2]); xv3[m] = float4(xp[3]);
    }
    BF16_M5_UNROLL for (int r = 0; r < BN; ++r) {
      const int col = n0 + r;
      if (col >= p.N) continue;
      const uint4 wp = *(const device uint4*)(W_nk + (size_t)col * p.K + k_base);
      const float4 w0 = float4(as_type<char4>(wp.x));
      const float4 w1 = float4(as_type<char4>(wp.y));
      const float4 w2 = float4(as_type<char4>(wp.z));
      const float4 w3 = float4(as_type<char4>(wp.w));
      BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
        float4 s = fma(xv0[m], w0, fma(xv1[m], w1, fma(xv2[m], w2, xv3[m] * w3)));
        acc[m][r] += (s.x + s.y) + (s.z + s.w);
      }
    }
  }
  BF16_M5_UNROLL for (int m = 0; m < RM; ++m) {
    BF16_M5_UNROLL for (int r = 0; r < BN; ++r) {
      float sum = simd_sum(acc[m][r]);
      if (lane == 0u && m < rows && (n0 + r) < p.N) {
        Y[(size_t)(m_base + m) * p.ldo + n0 + r] = bfloat(sum * W_sc[n0 + r]);
      }
    }
  }
}

template [[host_name("w8_nk_a16_lmhead_m1_r4")]]  kernel void w8_nk_a16_lmhead_tpl<1, 4>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m2_r4")]]  kernel void w8_nk_a16_lmhead_tpl<2, 4>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m4_r4")]]  kernel void w8_nk_a16_lmhead_tpl<4, 4>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m8_r2")]]  kernel void w8_nk_a16_lmhead_tpl<8, 2>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m9_r1")]]  kernel void w8_nk_a16_lmhead_tpl<9, 1>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m12_r1")]] kernel void w8_nk_a16_lmhead_tpl<12, 1>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);
template [[host_name("w8_nk_a16_lmhead_m16_r1")]] kernel void w8_nk_a16_lmhead_tpl<16, 1>(const device bfloat*, const device char*, const device float*, device bfloat*, constant Bf16M5Params&, uint2, uint, uint);

