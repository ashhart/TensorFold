// Bit-exact LBF11 Split-K GEMV (SK=2,3,4), Direct MMA (r=9..16), Gate+Down, and Multi-Row LMHead+Argmax (r=2..16).
#include "nc_dense_common.cuh"

// Decode 8 exact BF16 weights into FP32 registers (0-ULP bit-identical to checkpoint BF16).
__device__ __forceinline__ void nc_lbf11_sk_dec8_f(
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    uint64_t blk, uint32_t lane, uint32_t lane_mask, uint32_t e_base, float (&w)[8]) {
  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + blk * 256u + lane * 8u));
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp + blk * 24u + lane) : 0u;
  const uint8_t* ep = esc + __ldg(esc_off + blk);
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u) ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask))) : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    w[e] = __uint_as_float(((smb & 0x80u) << 24) | (exp << 23) | ((smb & 0x7Fu) << 16));
  }
}

// Decode 8 exact BF16 weights directly into packed uint4 (8x BF16, zero float ops, memcmp == 0!).
__device__ __forceinline__ uint4 nc_lbf11_dec8_bf8(
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    uint64_t blk, uint32_t lane, uint32_t lane_mask, uint32_t e_base) {
  const uint2 sm2 = __ldg(reinterpret_cast<const uint2*>(sm + blk * 256u + lane * 8u));
  const uint32_t my_bp = (lane < 24u) ? __ldg(bp + blk * 24u + lane) : 0u;
  const uint8_t* ep = esc + __ldg(esc_off + blk);
  uint32_t p[4];
#pragma unroll
  for (uint32_t e = 0u; e < 8u; ++e) {
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 0u);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 1u);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, my_bp, e * 3u + 2u);
    const uint32_t esc_mask = b0 & b1 & b2;
    const uint32_t ec = ((b0 >> lane) & 1u) | (((b1 >> lane) & 1u) << 1) | (((b2 >> lane) & 1u) << 2);
    const uint32_t exp = (ec == 7u) ? static_cast<uint32_t>(__ldg(ep + __popc(esc_mask & lane_mask))) : (e_base + ec);
    ep += __popc(esc_mask);
    const uint32_t word = (e < 4u) ? sm2.x : sm2.y;
    const uint32_t smb = (word >> ((e & 3u) * 8u)) & 0xFFu;
    const uint32_t bf = ((smb & 0x80u) << 8) | (exp << 7) | (smb & 0x7Fu);
    if ((e & 1u) == 0u) p[e >> 1] = bf;
    else p[e >> 1] |= (bf << 16);
  }
  return make_uint4(p[0], p[1], p[2], p[3]);
}

__device__ __forceinline__ float nc_sk_dot8(float4 x0, float4 x1, const float (&w)[8], float acc) {
  acc = fmaf(x0.x, w[0], acc); acc = fmaf(x0.y, w[1], acc);
  acc = fmaf(x0.z, w[2], acc); acc = fmaf(x0.w, w[3], acc);
  acc = fmaf(x1.x, w[4], acc); acc = fmaf(x1.y, w[5], acc);
  acc = fmaf(x1.z, w[6], acc); acc = fmaf(x1.w, w[7], acc);
  return acc;
}

// 1. INTRA-BLOCK SPLIT-K LBF11 GEMV: 1 output row/block, SK warps split G=K/256 blocks (zero extra metadata!).
template <typename OutT, int RB, int SK>
__device__ __forceinline__ void nc_lbf11_sk_gemv_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y, DenseArgs a, uint32_t e_base) {
  __shared__ float part[SK][RB];
  const uint32_t n = blockIdx.x;
  if (n >= a.N) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t G = a.K >> 8;
  const uint32_t g0 = (G * sg) / static_cast<uint32_t>(SK);
  const uint32_t g1 = (G * (sg + 1u)) / static_cast<uint32_t>(SK);
  const uint64_t b_base = static_cast<uint64_t>(n) * G;

  const uint32_t lane_mask = (1u << lane) - 1u;
  for (uint32_t r0 = 0u; r0 < a.rows; r0 += static_cast<uint32_t>(RB)) {
    const uint32_t rem = a.rows - r0;
    const uint32_t rn = (rem < static_cast<uint32_t>(RB)) ? rem : static_cast<uint32_t>(RB);
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (static_cast<uint32_t>(r) < rn) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

    const uint4* x0 = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r0) * a.x_stride);
    const uint32_t dx = (rn > 1u) ? (a.x_stride >> 3) : 0u;
    for (uint32_t g = g0; g < g1; ++g) {
      float w[8];
      nc_lbf11_sk_dec8_f(sm, bp, esc_off, esc, b_base + g, lane, lane_mask, e_base, w);
      const uint32_t koff = g * 32u + lane;
      if constexpr (RB == 2) {
        const uint4 xv0 = __ldg(x0 + koff);
        acc[0] = nc_sk_dot8(nc_bf16x4(make_uint2(xv0.x, xv0.y)), nc_bf16x4(make_uint2(xv0.z, xv0.w)), w, acc[0]);
        const uint4 xv1 = __ldg(x0 + dx + koff);
        acc[1] = nc_sk_dot8(nc_bf16x4(make_uint2(xv1.x, xv1.y)), nc_bf16x4(make_uint2(xv1.z, xv1.w)), w, acc[1]);
      } else {
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = __ldg(xp[r] + koff);
          acc[r] = nc_sk_dot8(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w, acc[r]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const float v = nc_warp_sum(acc[r]);
      if (lane == 0u) part[sg][r] = v;
    }
    __syncthreads();
    if (sg == 0u && lane < rn) {
      float tot = part[0][lane];
#pragma unroll
      for (int s = 1; s < SK; ++s) tot += part[s][lane];
      if (a.clamp_scale > 0.0f) tot = nc_clamped_relu2(tot, a.clamp_scale);
      Y[static_cast<uint64_t>(r0 + lane) * a.y_stride + n] = nc_cast_out<OutT>(tot);
    }
    if (r0 + static_cast<uint32_t>(RB) < a.rows) __syncthreads();
  }
}

#define NC_LBF11_SK_DEF(SYM, SK, RB) \
  extern "C" __global__ void __launch_bounds__(SK * 32) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y, \
      DenseArgs a, uint32_t e_base) { nc_lbf11_sk_gemv_impl<__nv_bfloat16, RB, SK>(X, sm, bp, eo, esc, Y, a, e_base); }

NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r1, 2, 1) NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r2, 2, 2) NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r3, 2, 3)
NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r4, 2, 4) NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r5, 2, 5) NC_LBF11_SK_DEF(nc_lbf11_sk2_bf16_r8, 2, 8)
NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r1, 3, 1) NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r2, 3, 2) NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r3, 3, 3)
NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r4, 3, 4) NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r5, 3, 5) NC_LBF11_SK_DEF(nc_lbf11_sk3_bf16_r8, 3, 8)
NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r1, 4, 1) NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r2, 4, 2) NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r3, 4, 3)
NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r4, 4, 4) NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r5, 4, 5) NC_LBF11_SK_DEF(nc_lbf11_sk4_bf16_r8, 4, 8)

// 2. INTRA-BLOCK SPLIT-K=4 FUSED GATE[512] + DOWN_PROJ[768] (1280 blocks x 128 th = 8x parallelism!).
template <int RB>
__device__ __forceinline__ void nc_lbf11_sk4_gd_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a, uint32_t e_base) {
  __shared__ float part[4][RB];
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n = blockIdx.x;
  if (n >= total_N) return;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = a.K >> 8;
  const uint32_t g0 = (G * sg) >> 2;
  const uint32_t g1 = (G * (sg + 1u)) >> 2;
  const uint64_t b_base = static_cast<uint64_t>(n) * G;

  for (uint32_t r0 = 0u; r0 < a.rows; r0 += static_cast<uint32_t>(RB)) {
    const uint32_t rem = a.rows - r0;
    const uint32_t rn = (rem < static_cast<uint32_t>(RB)) ? rem : static_cast<uint32_t>(RB);
    const uint4* xp[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (static_cast<uint32_t>(r) < rn) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.K);
    }
    float acc[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;

    for (uint32_t g = g0; g < g1; ++g) {
      float w[8];
      nc_lbf11_sk_dec8_f(sm, bp, eo, esc, b_base + g, lane, lane_mask, e_base, w);
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const uint4 xv = __ldg(xp[r] + g * 32u + lane);
        acc[r] = nc_sk_dot8(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w, acc[r]);
      }
    }
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const float v = nc_warp_sum(acc[r]);
      if (lane == 0u) part[sg][r] = v;
    }
    __syncthreads();
    if (sg == 0u && lane < rn) {
      const float tot = (part[0][lane] + part[1][lane]) + (part[2][lane] + part[3][lane]);
      const uint64_t rr = static_cast<uint64_t>(r0 + lane);
      if (n < a.N_gate) Y_gate[rr * a.N_gate + n] = tot;
      else Y_down[rr * a.N_down + (n - a.N_gate)] = __float2bfloat16(tot);
    }
    if (r0 + static_cast<uint32_t>(RB) < a.rows) __syncthreads();
  }
}

#define NC_LBF11_SK4_GD(SYM, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, \
      float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, \
      GateDownArgs a, uint32_t e_base) { nc_lbf11_sk4_gd_impl<RB>(X, sm, bp, eo, esc, Y_gate, Y_down, a, e_base); }

NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r1, 1) NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r2, 2) NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r3, 3)
NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r4, 4) NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r5, 5) NC_LBF11_SK4_GD(nc_lbf11_sk4_gd_r8, 8)

__device__ __forceinline__ uint32_t nc_swiz256(uint32_t row, uint32_t c8) {
  return (row << 5) | (c8 ^ (row & 7u));
}

// 3. 256-th (8-warp) Cooperative-Decode LBF11 Direct MMA (BM=16, BN=16, BK=256, 16 KiB SMEM, 48 regs, 100% occupancy!).
template <typename OutT, bool GATE_DOWN>
__device__ __forceinline__ void nc_lbf11_mma_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_down,
    uint32_t K, uint32_t N, uint32_t N_gate, uint32_t N_down,
    uint32_t rows, uint32_t x_stride, uint32_t y_stride, float clamp_scale, uint32_t e_base) {
  __shared__ uint4 sm_x[16u * 32u]; // 8 KiB XOR-swizzled
  __shared__ uint4 sm_w[16u * 32u]; // 8 KiB XOR-swizzled (16 KiB total -> 6 CTAs/SM = 48 warps/SM!)

  const uint32_t n0 = blockIdx.x * 16u;
  const uint32_t row0 = blockIdx.y * 16u;
  if (n0 >= N || row0 >= rows) return;
  const uint32_t rows_rem = (rows - row0 < 16u) ? (rows - row0) : 16u;
  const uint32_t cols_rem = (N - n0 < 16u) ? (N - n0) : 16u;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t G = K >> 8;

  float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
  const uint32_t a_idx0 = nc_swiz256(lane & 15u, lane >> 4);
  const uint32_t b_idx0 = nc_swiz256((sg & 1u) * 8u + (lane & 7u), (lane >> 3) & 1u);

  for (uint32_t g = 0u; g < G; ++g) {
    const uint32_t k0 = g << 8;
#pragma unroll
    for (uint32_t it = 0u; it < 2u; ++it) {
      const uint32_t idx = tid + it * 256u;
      const uint32_t rx = idx >> 5;
      const uint32_t c8 = idx & 31u;
      const bool live = (rx < rows_rem);
      nc_cp_async_cg_16_z(&sm_x[nc_swiz256(rx, c8)],
                          X + static_cast<uint64_t>(live ? (row0 + rx) : 0u) * x_stride + k0 + (c8 << 3), live);
    }
    nc_cp_async_commit();

    // All 8 warps cooperatively decode 2 weight rows each in parallel into XOR-swizzled sm_w.
#pragma unroll 1
    for (uint32_t p = 0u; p < 2u; ++p) {
      const uint32_t rloc = sg * 2u + p;
      const uint32_t ng = n0 + rloc;
      sm_w[nc_swiz256(rloc, lane)] = (ng < N)
          ? nc_lbf11_dec8_bf8(sm, bp, esc_off, esc, static_cast<uint64_t>(ng) * G + g, lane, lane_mask, e_base)
          : make_uint4(0u, 0u, 0u, 0u);
    }
    nc_cp_async_wait<0>();
    __syncthreads();

    if (sg < 2u) {
#pragma unroll 4
      for (uint32_t k8 = 0u; k8 < 32u; k8 += 2u) {
        uint32_t a0, a1, a2, a3, b0, b1;
        nc_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_idx0 ^ k8]);
        nc_ldmatrix_x2(b0, b1, &sm_w[b_idx0 ^ k8]);
        nc_mma_m16n8k16_bf16(acc, a0, a1, a2, a3, b0, b1);
      }
    }
    if (g + 1u < G) __syncthreads();
  }

  if (sg < 2u) {
    const uint32_t ra = gq, rb = gq + 8u;
    const uint32_t c0 = sg * 8u + 2u * tl;
    auto store_elem = [&](uint32_t rl, uint32_t cl, float v) {
      if constexpr (GATE_DOWN) {
        const uint32_t gn = n0 + cl;
        if (gn < N_gate) reinterpret_cast<float*>(Y)[static_cast<uint64_t>(row0 + rl) * N_gate + gn] = v;
        else Y_down[static_cast<uint64_t>(row0 + rl) * N_down + (gn - N_gate)] = __float2bfloat16(v);
      } else {
        if (clamp_scale > 0.0f) v = nc_clamped_relu2(v, clamp_scale);
        Y[static_cast<uint64_t>(row0 + rl) * y_stride + n0 + cl] = nc_cast_out<OutT>(v);
      }
    };
    if (ra < rows_rem) {
      if (c0 + 0u < cols_rem) store_elem(ra, c0 + 0u, acc[0]);
      if (c0 + 1u < cols_rem) store_elem(ra, c0 + 1u, acc[1]);
    }
    if (rb < rows_rem) {
      if (c0 + 0u < cols_rem) store_elem(rb, c0 + 0u, acc[2]);
      if (c0 + 1u < cols_rem) store_elem(rb, c0 + 1u, acc[3]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_mma_bf16(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) {
  nc_lbf11_mma_impl<__nv_bfloat16, false>(X, sm, bp, eo, esc, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale, e_base);
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_mma_f32(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) {
  nc_lbf11_mma_impl<float, false>(X, sm, bp, eo, esc, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale, e_base);
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_mma_gate_down(
    const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a, uint32_t e_base) {
  nc_lbf11_mma_impl<float, true>(X, sm, bp, eo, esc, Y_gate, Y_down, a.K, a.N_gate + a.N_down, a.N_gate, a.N_down, a.rows, a.K, a.N_gate, 0.0f, e_base);
}

// 4. 256-th (8-warp) Cooperative-Decode FUSED MULTI-ROW LBF11 MMA LM-HEAD + ARGMAX (r=1..16, 24 KiB SMEM, 0 spills!).
struct ArgmaxPartOut {
  float val;
  uint32_t idx;
};

__device__ __forceinline__ bool nc_sk_better(float v, uint32_t i, float bv, uint32_t bi) {
  return (v > bv) || (v == bv && i < bi);
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_lmhead_mma_argmax(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ parts,
    DenseArgs a, uint32_t e_base, uint32_t row_off,
    uint32_t part_off, uint32_t total_parts) {
  __shared__ uint4 sm_x[16u * 32u]; // 8 KiB
  __shared__ union {
    uint4 w[32u * 32u];             // 16 KiB -> 24 KiB total (4 CTAs/SM = 32 warps/SM!)
    float out[16u * 32u];
  } scr;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t G = a.K >> 8;

  const uint32_t n_tiles = (a.N + 31u) >> 5;
  const uint32_t tpt = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const uint32_t t_beg = blockIdx.x * tpt;
  const uint32_t t_end = (t_beg + tpt < n_tiles) ? (t_beg + tpt) : n_tiles;

  const uint32_t a_idx0 = nc_swiz256(lane & 15u, lane >> 4);
  const uint32_t b_idx0 = nc_swiz256((sg & 3u) * 8u + (lane & 7u), (lane >> 3) & 1u);

  // Each of the 8 warps tracks argmax for 2 rows: r = sg and r = sg + 8.
  float bv[2] = { -INFINITY, -INFINITY };
  uint32_t bi[2] = { 0xFFFFFFFFu, 0xFFFFFFFFu };

  for (uint32_t ti = t_beg; ti < t_end; ++ti) {
    const uint32_t n0 = ti * 32u;
    const uint32_t cr = (a.N - n0 < 32u) ? (a.N - n0) : 32u;
    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };

    for (uint32_t g = 0u; g < G; ++g) {
      const uint32_t k0 = g << 8;
#pragma unroll
      for (uint32_t it = 0u; it < 2u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t rx = idx >> 5;
        const uint32_t c8 = idx & 31u;
        const bool live = (rx < a.rows);
        nc_cp_async_cg_16_z(&sm_x[nc_swiz256(rx, c8)],
                            X + static_cast<uint64_t>(live ? rx : 0u) * a.x_stride + k0 + (c8 << 3), live);
      }
      nc_cp_async_commit();
      // All 8 warps cooperatively decode 4 weight rows each in parallel into scr.w[32, 256].
#pragma unroll 1
      for (uint32_t p = 0u; p < 4u; ++p) {
        const uint32_t rloc = sg * 4u + p;
        const uint32_t ng = n0 + rloc;
        scr.w[nc_swiz256(rloc, lane)] = (ng < a.N)
            ? nc_lbf11_dec8_bf8(sm, bp, esc_off, esc, static_cast<uint64_t>(ng) * G + g, lane, lane_mask, e_base)
            : make_uint4(0u, 0u, 0u, 0u);
      }
      nc_cp_async_wait<0>();
      __syncthreads();
      if (sg < 4u) {
#pragma unroll 4
        for (uint32_t k8 = 0u; k8 < 32u; k8 += 2u) {
          uint32_t a0, a1, a2, a3, b0, b1;
          nc_ldmatrix_x4(a0, a1, a2, a3, &sm_x[a_idx0 ^ k8]);
          nc_ldmatrix_x2(b0, b1, &scr.w[b_idx0 ^ k8]);
          nc_mma_m16n8k16_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
      }
      __syncthreads();
    }

    if (sg < 4u) {
      const uint32_t c0 = sg * 8u + 2u * tl;
      scr.out[gq * 32u + c0 + 0u] = acc[0];
      scr.out[gq * 32u + c0 + 1u] = acc[1];
      scr.out[(gq + 8u) * 32u + c0 + 0u] = acc[2];
      scr.out[(gq + 8u) * 32u + c0 + 1u] = acc[3];
    }
    __syncthreads();

    const uint32_t tok_id = (lane < cr) ? ((row_lut != nullptr) ? __ldg(row_lut + n0 + lane) : (row_off + n0 + lane)) : 0xFFFFFFFFu;
#pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
      const uint32_t r = sg + ri * 8u;
      if (r < a.rows) {
        float lv = (lane < cr) ? scr.out[r * 32u + lane] : -INFINITY;
        uint32_t li = tok_id;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          const float ov = __shfl_down_sync(0xFFFFFFFFu, lv, off);
          const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, li, off);
          if (nc_sk_better(ov, oi, lv, li)) { lv = ov; li = oi; }
        }
        if (lane == 0u && nc_sk_better(lv, li, bv[ri], bi[ri])) { bv[ri] = lv; bi[ri] = li; }
      }
    }
    if (ti + 1u < t_end) __syncthreads();
  }

  if (lane == 0u) {
#pragma unroll
    for (uint32_t ri = 0u; ri < 2u; ++ri) {
      const uint32_t r = sg + ri * 8u;
      if (r < a.rows) parts[static_cast<uint64_t>(r) * total_parts + part_off + blockIdx.x] = { bv[ri], bi[ri] };
    }
  }
}

// Multi-row argmax join: grid.x = rows, block = 256.
extern "C" __global__ void __launch_bounds__(256) nc_lbf11_lmhead_argmax_join_mr(
    const ArgmaxPartOut* __restrict__ parts,
    uint32_t* __restrict__ out_tok,
    uint32_t n_parts) {
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const ArgmaxPartOut* rp = parts + static_cast<uint64_t>(row) * n_parts;
  float bv = -INFINITY;
  uint32_t bi = 0xFFFFFFFFu;
  for (uint32_t i = tid; i < n_parts; i += 256u) {
    const ArgmaxPartOut p = rp[i];
    if (nc_sk_better(p.val, p.idx, bv, bi)) { bv = p.val; bi = p.idx; }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
    const uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
    if (nc_sk_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
  }
  if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
  __syncthreads();
  if (tid == 0u) {
    float rv = s_v[0];
    uint32_t ri = s_i[0];
    for (uint32_t w = 1u; w < 8u; ++w) {
      if (nc_sk_better(s_v[w], s_i[w], rv, ri)) { rv = s_v[w]; ri = s_i[w]; }
    }
    out_tok[row] = ri;
  }
}

// 5. REGISTER-STREAMING MULTI-ROW LBF11 LM-HEAD + ARGMAX (RB=2..8, ZERO smem weights, 0-ULP identical to r=1!).
template <int RB>
__device__ __forceinline__ void nc_lbf11_lmhead_reg_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ parts,
    DenseArgs a, uint32_t e_base, uint32_t row_off,
    uint32_t part_off, uint32_t total_parts) {
  __shared__ float s_bv[4][RB];
  __shared__ uint32_t s_bi[4][RB];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t lane_mask = (1u << lane) - 1u;
  const uint32_t G = a.K >> 8;

  const uint32_t blk_rows = (a.N + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < a.N) ? (row_beg + blk_rows) : a.N;

  for (uint32_t r0 = 0u; r0 < a.rows; r0 += static_cast<uint32_t>(RB)) {
    const uint32_t rem = a.rows - r0;
    const uint32_t rn = (rem < static_cast<uint32_t>(RB)) ? rem : static_cast<uint32_t>(RB);
    const uint4* xp[RB];
    float bv[RB];
    uint32_t bi[RB];
#pragma unroll
    for (int r = 0; r < RB; ++r) {
      const uint32_t rr = (static_cast<uint32_t>(r) < rn) ? (r0 + static_cast<uint32_t>(r)) : (a.rows - 1u);
      xp[r] = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(rr) * a.x_stride);
      bv[r] = -INFINITY;
      bi[r] = 0xFFFFFFFFu;
    }

    for (uint32_t n = row_beg + sg; n < row_end; n += 4u) {
      const uint64_t b_base = static_cast<uint64_t>(n) * G;
      float acc[RB];
#pragma unroll
      for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
      for (uint32_t g = 0u; g < G; ++g) {
        float w[8];
        nc_lbf11_sk_dec8_f(sm, bp, esc_off, esc, b_base + g, lane, lane_mask, e_base, w);
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = __ldg(xp[r] + g * 32u + lane);
          acc[r] = nc_sk_dot8(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w, acc[r]);
        }
      }
      const uint32_t id = (lane == 0u) ? ((row_lut != nullptr) ? __ldg(row_lut + n) : (row_off + n)) : 0u;
#pragma unroll
      for (int r = 0; r < RB; ++r) {
        const float v = nc_warp_sum(acc[r]);
        if (lane == 0u && nc_sk_better(v, id, bv[r], bi[r])) { bv[r] = v; bi[r] = id; }
      }
    }

    if (lane == 0u) {
#pragma unroll
      for (int r = 0; r < RB; ++r) { s_bv[sg][r] = bv[r]; s_bi[sg][r] = bi[r]; }
    }
    __syncthreads();
    if (tid < rn) {
      float rv = s_bv[0][tid];
      uint32_t ri = s_bi[0][tid];
#pragma unroll
      for (int w = 1; w < 4; ++w) {
        if (nc_sk_better(s_bv[w][tid], s_bi[w][tid], rv, ri)) { rv = s_bv[w][tid]; ri = s_bi[w][tid]; }
      }
      parts[static_cast<uint64_t>(r0 + tid) * total_parts + part_off + blockIdx.x] = { rv, ri };
    }
    if (r0 + static_cast<uint32_t>(RB) < a.rows) __syncthreads();
  }
}

#define NC_LBF11_LMH_REG(SYM, RB) \
  extern "C" __global__ void __launch_bounds__(128) SYM( \
      const __nv_bfloat16* __restrict__ X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, const uint32_t* __restrict__ lut, \
      ArgmaxPartOut* __restrict__ parts, DenseArgs a, uint32_t e_base, uint32_t row_off, \
      uint32_t part_off, uint32_t total_parts) { \
    nc_lbf11_lmhead_reg_impl<RB>(X, sm, bp, eo, esc, lut, parts, a, e_base, row_off, part_off, total_parts); }

NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r2, 2) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r3, 3) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r4, 4)
NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r5, 5) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r8, 8)
