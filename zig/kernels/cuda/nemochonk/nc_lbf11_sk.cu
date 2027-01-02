// Bit-exact LBF11 Split-K GEMV (SK=2,3,4), Direct MMA (r=9..16), Gate+Down, and Multi-Row LMHead+Argmax (r=2..16).
#include "nc_dense_common.cuh"

// 1. INTRA-BLOCK SPLIT-K LBF11 GEMV: 1 output row/block, SK warps split G=K/256 blocks, g+1 pipelined.
template <typename OutT, int RB, int SK>
__device__ __forceinline__ void nc_lbf11_sk_gemv_impl(
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y, DenseArgs a, uint32_t e_base) {
  qmm_frag::grid_launch();
  __shared__ float part[SK][RB];
  const uint32_t n = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t G = a.K >> 8;
  const uint32_t g0 = (G * sg) / static_cast<uint32_t>(SK);
  const uint32_t g1 = (G * (sg + 1u)) / static_cast<uint32_t>(SK);
  const bool live = (n < a.N);
  const uint64_t b_base = static_cast<uint64_t>(live ? n : 0u) * G;
  NcLbf11Raw raw0_pre;
  if (live && g0 < g1) raw0_pre = nc_lbf11_fetch_raw(sm, bp, b_base + g0, lane);
  qmm_frag::grid_wait();
  if (!live) return;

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
    if (g0 < g1) {
      NcLbf11Raw raw = (r0 == 0u) ? raw0_pre : nc_lbf11_fetch_raw(sm, bp, b_base + g0, lane);
      for (uint32_t g = g0; g < g1; ++g) {
        NcLbf11Raw raw_n;
        const bool has_nxt = (g + 1u < g1);
        if (has_nxt) raw_n = nc_lbf11_fetch_raw(sm, bp, b_base + g + 1u, lane);
        const uint4 wv = nc_lbf11_unpack_u4(raw, esc_off, esc, b_base + g, lane, e_base);
        const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
        const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
        const uint32_t koff = g * 32u + lane;
        if constexpr (RB == 2) {
          const uint4 xv0 = x0[koff];
          acc[0] = nc_lbf11_dot8_f4(nc_bf16x4(make_uint2(xv0.x, xv0.y)), nc_bf16x4(make_uint2(xv0.z, xv0.w)), w0, w1, acc[0]);
          const uint4 xv1 = x0[dx + koff];
          acc[1] = nc_lbf11_dot8_f4(nc_bf16x4(make_uint2(xv1.x, xv1.y)), nc_bf16x4(make_uint2(xv1.z, xv1.w)), w0, w1, acc[1]);
        } else {
#pragma unroll
          for (int r = 0; r < RB; ++r) {
            const uint4 xv = xp[r][koff];
            acc[r] = nc_lbf11_dot8_f4(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w0, w1, acc[r]);
          }
        }
        if (has_nxt) raw = raw_n;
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
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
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
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down,
    GateDownArgs a, uint32_t e_base) {
  qmm_frag::grid_launch();
  __shared__ float part[4][RB];
  const uint32_t total_N = a.N_gate + a.N_down;
  const uint32_t n = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t G = a.K >> 8;
  const uint32_t g0 = (G * sg) >> 2;
  const uint32_t g1 = (G * (sg + 1u)) >> 2;
  const bool live = (n < total_N);
  const uint64_t b_base = static_cast<uint64_t>(live ? n : 0u) * G;
  NcLbf11Raw raw0_pre;
  if (live && g0 < g1) raw0_pre = nc_lbf11_fetch_raw(sm, bp, b_base + g0, lane);
  qmm_frag::grid_wait();
  if (!live) return;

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

    if (g0 < g1) {
      NcLbf11Raw raw = (r0 == 0u) ? raw0_pre : nc_lbf11_fetch_raw(sm, bp, b_base + g0, lane);
      for (uint32_t g = g0; g < g1; ++g) {
        NcLbf11Raw raw_n;
        const bool has_nxt = (g + 1u < g1);
        if (has_nxt) raw_n = nc_lbf11_fetch_raw(sm, bp, b_base + g + 1u, lane);
        const uint4 wv = nc_lbf11_unpack_u4(raw, eo, esc, b_base + g, lane, e_base);
        const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
        const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
#pragma unroll
        for (int r = 0; r < RB; ++r) {
          const uint4 xv = xp[r][g * 32u + lane];
          acc[r] = nc_lbf11_dot8_f4(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w0, w1, acc[r]);
        }
        if (has_nxt) raw = raw_n;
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
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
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
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    OutT* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_down,
    uint32_t K, uint32_t N, uint32_t N_gate, uint32_t N_down,
    uint32_t rows, uint32_t x_stride, uint32_t y_stride, float clamp_scale, uint32_t e_base) {
  qmm_frag::grid_launch();
  __shared__ uint4 sm_x[16u * 32u]; // 8 KiB XOR-swizzled
  __shared__ uint4 sm_w[16u * 32u]; // 8 KiB XOR-swizzled (16 KiB total -> 6 CTAs/SM = 48 warps/SM!)

  const uint32_t n0 = blockIdx.x * 16u;
  const uint32_t row0 = blockIdx.y * 16u;
  qmm_frag::grid_wait();
  if (n0 >= N || row0 >= rows) return;
  const uint32_t rows_rem = (rows - row0 < 16u) ? (rows - row0) : 16u;
  const uint32_t cols_rem = (N - n0 < 16u) ? (N - n0) : 16u;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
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
    const uint32_t rl0 = sg * 2u;
    const uint32_t ng0 = n0 + rl0;
    const uint32_t ng1 = ng0 + 1u;
    const bool h0 = (ng0 < N);
    const bool h1 = (ng1 < N);
    const uint64_t blk0 = static_cast<uint64_t>(ng0) * G + g;
    const uint64_t blk1 = static_cast<uint64_t>(ng1) * G + g;
    const NcLbf11Raw raw0 = h0 ? nc_lbf11_fetch_raw(sm, bp, blk0, lane) : NcLbf11Raw{};
    const NcLbf11Raw raw1 = h1 ? nc_lbf11_fetch_raw(sm, bp, blk1, lane) : NcLbf11Raw{};
    sm_w[nc_swiz256(rl0 + 0u, lane)] = h0
        ? nc_lbf11_unpack_u4(raw0, esc_off, esc, blk0, lane, e_base)
        : make_uint4(0u, 0u, 0u, 0u);
    sm_w[nc_swiz256(rl0 + 1u, lane)] = h1
        ? nc_lbf11_unpack_u4(raw1, esc_off, esc, blk1, lane, e_base)
        : make_uint4(0u, 0u, 0u, 0u);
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
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, __nv_bfloat16* __restrict__ Y,
    DenseArgs a, uint32_t e_base) {
  nc_lbf11_mma_impl<__nv_bfloat16, false>(X, sm, bp, eo, esc, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale, e_base);
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_mma_f32(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, float* __restrict__ Y,
    DenseArgs a, uint32_t e_base) {
  nc_lbf11_mma_impl<float, false>(X, sm, bp, eo, esc, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale, e_base);
}

extern "C" __global__ void __launch_bounds__(256) nc_lbf11_mma_gate_down(
    const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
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
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ parts,
    DenseArgs a, uint32_t e_base, uint32_t row_off,
    uint32_t part_off, uint32_t total_parts) {
  qmm_frag::grid_launch();
  __shared__ uint4 sm_x[16u * 32u]; // 8 KiB
  __shared__ union {
    uint4 w[32u * 32u];             // 16 KiB -> 24 KiB total (4 CTAs/SM = 32 warps/SM!)
    float out[16u * 32u];
  } scr;

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;
  const uint32_t G = a.K >> 8;

  const uint32_t n_tiles = (a.N + 31u) >> 5;
  const uint32_t tpt = (n_tiles + gridDim.x - 1u) / gridDim.x;
  const uint32_t t_beg = blockIdx.x * tpt;
  const uint32_t t_end = (t_beg + tpt < n_tiles) ? (t_beg + tpt) : n_tiles;

  const uint32_t a_idx0 = nc_swiz256(lane & 15u, lane >> 4);
  const uint32_t b_idx0 = nc_swiz256((sg & 3u) * 8u + (lane & 7u), (lane >> 3) & 1u);
  qmm_frag::grid_wait();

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
      for (uint32_t p = 0u; p < 4u; p += 2u) {
        const uint32_t r0 = sg * 4u + p;
        const uint32_t ng0 = n0 + r0;
        const uint32_t ng1 = ng0 + 1u;
        const bool h0 = (ng0 < a.N);
        const bool h1 = (ng1 < a.N);
        const uint64_t blk0 = static_cast<uint64_t>(ng0) * G + g;
        const uint64_t blk1 = static_cast<uint64_t>(ng1) * G + g;
        const NcLbf11Raw raw0 = h0 ? nc_lbf11_fetch_raw(sm, bp, blk0, lane) : NcLbf11Raw{};
        const NcLbf11Raw raw1 = h1 ? nc_lbf11_fetch_raw(sm, bp, blk1, lane) : NcLbf11Raw{};
        scr.w[nc_swiz256(r0 + 0u, lane)] = h0
            ? nc_lbf11_unpack_u4(raw0, esc_off, esc, blk0, lane, e_base)
            : make_uint4(0u, 0u, 0u, 0u);
        scr.w[nc_swiz256(r0 + 1u, lane)] = h1
            ? nc_lbf11_unpack_u4(raw1, esc_off, esc, blk1, lane, e_base)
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
    const ArgmaxPartOut* parts,
    uint32_t* __restrict__ out_tok,
    uint32_t n_parts) {
  qmm_frag::grid_launch();
  __shared__ float s_v[8];
  __shared__ uint32_t s_i[8];
  const uint32_t row = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const ArgmaxPartOut* rp = parts + static_cast<uint64_t>(row) * n_parts;
  qmm_frag::grid_wait();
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
    const __nv_bfloat16* X,
    const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp,
    const uint32_t* __restrict__ esc_off, const uint8_t* __restrict__ esc,
    const uint32_t* __restrict__ row_lut,
    ArgmaxPartOut* __restrict__ parts,
    DenseArgs a, uint32_t e_base, uint32_t row_off,
    uint32_t part_off, uint32_t total_parts) {
  qmm_frag::grid_launch();
  __shared__ float s_bv[4][RB];
  __shared__ uint32_t s_bi[4][RB];
  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t G = a.K >> 8;

  const uint32_t blk_rows = (a.N + gridDim.x - 1u) / gridDim.x;
  const uint32_t row_beg = blockIdx.x * blk_rows;
  const uint32_t row_end = (row_beg + blk_rows < a.N) ? (row_beg + blk_rows) : a.N;
  qmm_frag::grid_wait();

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
      if (G > 0u) {
        NcLbf11Raw raw = nc_lbf11_fetch_raw(sm, bp, b_base, lane);
        for (uint32_t g = 0u; g < G; ++g) {
          NcLbf11Raw raw_n;
          const bool has_nxt = (g + 1u < G);
          if (has_nxt) raw_n = nc_lbf11_fetch_raw(sm, bp, b_base + g + 1u, lane);
          const uint4 wv = nc_lbf11_unpack_u4(raw, esc_off, esc, b_base + g, lane, e_base);
          const float4 w0 = nc_bf16x4(make_uint2(wv.x, wv.y));
          const float4 w1 = nc_bf16x4(make_uint2(wv.z, wv.w));
#pragma unroll
          for (int r = 0; r < RB; ++r) {
            const uint4 xv = xp[r][g * 32u + lane];
            acc[r] = nc_lbf11_dot8_f4(nc_bf16x4(make_uint2(xv.x, xv.y)), nc_bf16x4(make_uint2(xv.z, xv.w)), w0, w1, acc[r]);
          }
          if (has_nxt) raw = raw_n;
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
      const __nv_bfloat16* X, const uint8_t* __restrict__ sm, const uint32_t* __restrict__ bp, \
      const uint32_t* __restrict__ eo, const uint8_t* __restrict__ esc, const uint32_t* __restrict__ lut, \
      ArgmaxPartOut* __restrict__ parts, DenseArgs a, uint32_t e_base, uint32_t row_off, \
      uint32_t part_off, uint32_t total_parts) { \
    nc_lbf11_lmhead_reg_impl<RB>(X, sm, bp, eo, esc, lut, parts, a, e_base, row_off, part_off, total_parts); }

NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r2, 2) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r3, 3) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r4, 4)
NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r5, 5) NC_LBF11_LMH_REG(nc_lbf11_lmhead_reg_r8, 8)
