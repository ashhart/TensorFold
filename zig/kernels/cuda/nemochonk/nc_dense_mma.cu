// 3-stage cp.async + XOR-swizzled ldmatrix exact BF16 Blackwell MMA prefill GEMM, fused gate+down, thin-N.
#include "nc_dense_common.cuh"

__device__ __forceinline__ void nc_swizzle_gn8(
    uint32_t bx, uint32_t by, uint32_t N, uint32_t rows, uint32_t BM, uint32_t BN,
    uint32_t& n_tile, uint32_t& m_tile) {
  n_tile = bx;
  m_tile = by;
  const uint32_t nx = (N + BN - 1u) / BN;
  const uint32_t ny = (rows + BM - 1u) / BM;
  if (nx > 8u && ny > 1u) {
    constexpr uint32_t GN = 8u;
    const uint32_t lin = by * nx + bx;
    const uint32_t strip_tgs = GN * ny;
    const uint32_t strip = lin / strip_tgs;
    const uint32_t rem = lin - strip * strip_tgs;
    const uint32_t n_base = strip * GN;
    const uint32_t cur_gn = (nx - n_base < GN) ? (nx - n_base) : GN;
    m_tile = rem / cur_gn;
    n_tile = n_base + (rem - m_tile * cur_gn);
  }
}

template <typename OutT, bool GATE_DOWN>
__device__ __forceinline__ void nc_bf16_mma_core(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    __nv_bfloat16* __restrict__ Y_down,
    uint32_t K, uint32_t total_N, uint32_t N_gate, uint32_t N_down,
    uint32_t rows, uint32_t x_stride, uint32_t y_stride, float clamp_scale) {
  constexpr uint32_t BM = 64u, BN = 128u, BK = 32u, STAGES = 3u;
  qmm_frag::grid_launch();
  uint32_t n_tile, m_tile;
  nc_swizzle_gn8(blockIdx.x, blockIdx.y, total_N, rows, BM, BN, n_tile, m_tile);
  const uint32_t n0 = n_tile * BN;
  const uint32_t row0 = m_tile * BM;
  if (n0 >= total_N || row0 >= rows) return;
  const uint32_t rows_rem = (rows - row0 < BM) ? (rows - row0) : BM;
  const uint32_t cols_rem = (total_N - n0 < BN) ? (total_N - n0) : BN;

  // 3-stage 2-bit XOR-swizzled tiles: 32 bf16/row = 4 uint4 chunks/row -> 36 KiB total, 0 bank conflicts.
  __shared__ uint4 sm_x[STAGES][BM * 4u];
  __shared__ uint4 sm_w[STAGES][BN * 4u];

  const uint32_t tid = threadIdx.x;
  const uint32_t sg = tid >> 5;
  const uint32_t lane = tid & 31u;
  const uint32_t gq = lane >> 2;
  const uint32_t tl = lane & 3u;

  float acc[2][4][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

  const uint32_t rx = tid >> 2, c8x = tid & 3u;
  const uint32_t rw = tid >> 1, c8w = (tid & 1u) << 1;
  const bool x_live = rx < rows_rem;
  const bool w_live = rw < cols_rem;
  const __nv_bfloat16* x_src = X + static_cast<uint64_t>(x_live ? (row0 + rx) : 0u) * x_stride + (c8x << 3);
  const __nv_bfloat16* w_src = W + static_cast<uint64_t>(w_live ? (n0 + rw) : 0u) * K + (c8w << 3);
  const uint32_t x_dst = nc_swiz32(rx, c8x);
  const uint32_t w_dst0 = nc_swiz32(rw, c8w + 0u);
  const uint32_t w_dst1 = nc_swiz32(rw, c8w + 1u);

  const uint32_t wm = (sg >> 2) * 32u;
  const uint32_t wn = (sg & 3u) * 32u;
  const uint32_t a_idx0 = nc_swiz32(wm + (lane & 15u), lane >> 4);
  const uint32_t a_idx1 = nc_swiz32(wm + 16u + (lane & 15u), lane >> 4);
  const uint32_t b_idx0 = nc_swiz32(wn + ((lane >> 4) << 3) + (lane & 7u), (lane >> 3) & 1u);
  const uint32_t b_idx1 = nc_swiz32(wn + 16u + ((lane >> 4) << 3) + (lane & 7u), (lane >> 3) & 1u);

  auto issue_tile = [&](uint32_t k0, uint32_t st) {
    nc_cp_async_cg_16_z(&sm_x[st][x_dst], x_src + k0, x_live);
    nc_cp_async_cg_16_z(&sm_w[st][w_dst0], w_src + k0, w_live);
    nc_cp_async_cg_16_z(&sm_w[st][w_dst1], w_src + k0 + 8u, w_live);
    nc_cp_async_commit();
  };

  // Prime stages 0 and 1 after waiting on predecessor writes to X.
  qmm_frag::grid_wait();
  issue_tile(0u, 0u);
  const bool has_k1 = (BK < K);
  if (has_k1) {
    issue_tile(BK, 1u);
    nc_cp_async_wait<1>();
  } else {
    nc_cp_async_wait<0>();
  }
  __syncthreads();

  uint32_t stage = 0u;
  for (uint32_t k0 = 0u; k0 < K; k0 += BK) {
    const uint32_t pref_k = k0 + 2u * BK;
    if (pref_k < K) {
      const uint32_t pref_st = (stage + 2u < STAGES) ? (stage + 2u) : (stage + 2u - STAGES);
      issue_tile(pref_k, pref_st);
    }

#pragma unroll
    for (uint32_t k8 = 0u; k8 < 4u; k8 += 2u) {
      uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
      nc_ldmatrix_x4(b0, b1, b2, b3, &sm_w[stage][b_idx0 ^ k8]);
      nc_ldmatrix_x4(b4, b5, b6, b7, &sm_w[stage][b_idx1 ^ k8]);
      uint32_t a0, a1, a2, a3;
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_x[stage][a_idx0 ^ k8]);
      nc_mma_m16n8k16_bf16(acc[0][0], a0, a1, a2, a3, b0, b1);
      nc_mma_m16n8k16_bf16(acc[0][1], a0, a1, a2, a3, b2, b3);
      nc_mma_m16n8k16_bf16(acc[0][2], a0, a1, a2, a3, b4, b5);
      nc_mma_m16n8k16_bf16(acc[0][3], a0, a1, a2, a3, b6, b7);
      nc_ldmatrix_x4(a0, a1, a2, a3, &sm_x[stage][a_idx1 ^ k8]);
      nc_mma_m16n8k16_bf16(acc[1][0], a0, a1, a2, a3, b0, b1);
      nc_mma_m16n8k16_bf16(acc[1][1], a0, a1, a2, a3, b2, b3);
      nc_mma_m16n8k16_bf16(acc[1][2], a0, a1, a2, a3, b4, b5);
      nc_mma_m16n8k16_bf16(acc[1][3], a0, a1, a2, a3, b6, b7);
    }

    if (k0 + BK < K) {
      if (pref_k < K) nc_cp_async_wait<1>();
      else nc_cp_async_wait<0>();
      __syncthreads();
    }
    stage = (stage + 1u < STAGES) ? (stage + 1u) : 0u;
  }

  auto store_one = [&](uint32_t rl, uint32_t cl, float v) {
    if constexpr (GATE_DOWN) {
      const uint32_t gn = n0 + cl;
      if (gn < N_gate) reinterpret_cast<float*>(Y)[static_cast<uint64_t>(row0 + rl) * N_gate + gn] = v;
      else Y_down[static_cast<uint64_t>(row0 + rl) * N_down + (gn - N_gate)] = __float2bfloat16(v);
    } else {
      if (clamp_scale > 0.0f) v = nc_clamped_relu2(v, clamp_scale);
      Y[static_cast<uint64_t>(row0 + rl) * y_stride + n0 + cl] = nc_cast_out<OutT>(v);
    }
  };

  auto store_pair = [&](uint32_t rl, uint32_t c0, float v0, float v1) {
    if (c0 + 1u < cols_rem) {
      if constexpr (GATE_DOWN) {
        const uint32_t gn = n0 + c0;
        if ((gn + 1u < N_gate) && ((N_gate & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0u)) {
          *reinterpret_cast<float2*>(reinterpret_cast<float*>(Y) + static_cast<uint64_t>(row0 + rl) * N_gate + gn) = make_float2(v0, v1);
          return;
        }
        if ((gn >= N_gate) && ((N_gate & 1u) == 0u) && ((N_down & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_down) & 3u) == 0u)) {
          *reinterpret_cast<uint32_t*>(Y_down + static_cast<uint64_t>(row0 + rl) * N_down + (gn - N_gate)) = nc_pack_bf2_u32(v0, v1);
          return;
        }
      } else {
        if (clamp_scale > 0.0f) { v0 = nc_clamped_relu2(v0, clamp_scale); v1 = nc_clamped_relu2(v1, clamp_scale); }
        const uint64_t off = static_cast<uint64_t>(row0 + rl) * y_stride + n0 + c0;
        if constexpr (sizeof(OutT) == 2) {
          if (((y_stride & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 3u) == 0u)) {
            *reinterpret_cast<uint32_t*>(Y + off) = nc_pack_bf2_u32(v0, v1);
            return;
          }
        } else {
          if (((y_stride & 1u) == 0u) && ((reinterpret_cast<uintptr_t>(Y) & 7u) == 0u)) {
            *reinterpret_cast<float2*>(Y + off) = make_float2(v0, v1);
            return;
          }
        }
        Y[off + 0u] = nc_cast_out<OutT>(v0);
        Y[off + 1u] = nc_cast_out<OutT>(v1);
        return;
      }
    }
    if (c0 + 0u < cols_rem) store_one(rl, c0 + 0u, v0);
    if (c0 + 1u < cols_rem) store_one(rl, c0 + 1u, v1);
  };

#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t ra = wm + mt * 16u + gq, rb = ra + 8u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      if (ra < rows_rem) store_pair(ra, c0, acc[mt][nt][0], acc[mt][nt][1]);
      if (rb < rows_rem) store_pair(rb, c0, acc[mt][nt][2], acc[mt][nt][3]);
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_mma_bf16(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y, DenseArgs a) {
  nc_bf16_mma_core<__nv_bfloat16, false>(X, W, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale);
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_mma_f32(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, DenseArgs a) {
  nc_bf16_mma_core<float, false>(X, W, Y, nullptr, a.K, a.N, 0u, 0u, a.rows, a.x_stride, a.y_stride, a.clamp_scale);
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_mma_gate_down(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y_gate, __nv_bfloat16* __restrict__ Y_down, GateDownArgs a) {
  nc_bf16_mma_core<float, true>(X, W, Y_gate, Y_down, a.K, a.N_gate + a.N_down, a.N_gate, a.N_down, a.rows, a.K, a.N_gate, 0.0f);
}

// Row-parallel exact BF16 GEMM for thin N (< 64, rows >= 16, K % 8 == 0), e.g. DSA indexer weights_proj [4, 3072].
template <typename OutT>
__device__ __forceinline__ void nc_bf16_thin_n_impl(
    const __nv_bfloat16* X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  qmm_frag::grid_launch();
  const uint32_t sg = threadIdx.x >> 5;
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t r = blockIdx.x * 4u + sg;
  if (r >= a.rows) return;
  const uint32_t blocks = a.K >> 3;
  const uint4* xr = reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(r) * a.x_stride);
  const uint4* W4 = reinterpret_cast<const uint4*>(W);
  const uint64_t ws4 = static_cast<uint64_t>(blocks);
  const uint64_t pol = tf_common::ld_nc_evict_pol();
  qmm_frag::grid_wait();
  for (uint32_t n0 = 0u; n0 < a.N; n0 += 8u) {
    const uint32_t nn = (a.N - n0 < 8u) ? (a.N - n0) : 8u;
    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    for (uint32_t b = lane; b < blocks; b += 32u) {
      const uint4 xv = xr[b];
      const float4 x0 = nc_bf16x4(make_uint2(xv.x, xv.y));
      const float4 x1 = nc_bf16x4(make_uint2(xv.z, xv.w));
      for (uint32_t j = 0u; j < nn; ++j) {
        const uint4 wv = tf_common::ld_nc_evict(W4 + static_cast<uint64_t>(n0 + j) * ws4 + b, pol);
        acc[j] += nc_dot4(x0, nc_bf16x4(make_uint2(wv.x, wv.y))) + nc_dot4(x1, nc_bf16x4(make_uint2(wv.z, wv.w)));
      }
    }
    for (uint32_t j = 0u; j < nn; ++j) {
      float v = nc_warp_sum(acc[j]);
      if (lane == 0u) {
        if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
        Y[static_cast<uint64_t>(r) * a.y_stride + n0 + j] = nc_cast_out<OutT>(v);
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(128) nc_bf16_thin_n_bf16(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y, DenseArgs a) {
  nc_bf16_thin_n_impl<__nv_bfloat16>(X, W, Y, a);
}

extern "C" __global__ void __launch_bounds__(128) nc_bf16_thin_n_f32(
    const __nv_bfloat16* X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, DenseArgs a) {
  nc_bf16_thin_n_impl<float>(X, W, Y, a);
}
