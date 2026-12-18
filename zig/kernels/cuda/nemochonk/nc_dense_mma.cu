// Double-buffered exact BF16 Blackwell MMA m16n8k16 prefill GEMM fallback (BM=64, BN=128, BK=32).
#include "nc_dense_common.cuh"

__device__ __forceinline__ void nc_bf16_mma_load_tile(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* sm_x,
    __nv_bfloat16* sm_w,
    uint32_t k0, uint32_t row0, uint32_t n0,
    uint32_t rx, uint32_t cx, bool x_live,
    uint32_t rw, uint32_t cw, bool w_live,
    DenseArgs a) {
  constexpr uint32_t LD = 40u;
  uint4* xdst = reinterpret_cast<uint4*>(sm_x + rx * LD + cx);
  if (x_live) {
    *xdst = __ldg(reinterpret_cast<const uint4*>(X + static_cast<uint64_t>(row0 + rx) * a.x_stride + k0 + cx));
  } else {
    *xdst = make_uint4(0u, 0u, 0u, 0u);
  }
  uint4* wdst = reinterpret_cast<uint4*>(sm_w + rw * LD + cw);
  if (w_live) {
    const __nv_bfloat16* wp = W + static_cast<uint64_t>(n0 + rw) * a.K + k0 + cw;
    wdst[0] = __ldg(reinterpret_cast<const uint4*>(wp));
    wdst[1] = __ldg(reinterpret_cast<const uint4*>(wp + 8u));
  } else {
    wdst[0] = make_uint4(0u, 0u, 0u, 0u);
    wdst[1] = make_uint4(0u, 0u, 0u, 0u);
  }
}

template <typename OutT>
__device__ __forceinline__ void nc_bf16_mma_impl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    OutT* __restrict__ Y,
    DenseArgs a) {
  constexpr uint32_t BM = 64u, BN = 128u, BK = 32u, LD = 40u;
  const uint32_t n0 = blockIdx.x * BN;
  const uint32_t row0 = blockIdx.y * BM;
  if (n0 >= a.N || row0 >= a.rows) return;
  const uint32_t rows_rem = (a.rows - row0 < BM) ? (a.rows - row0) : BM;
  const uint32_t cols_rem = (a.N - n0 < BN) ? (a.N - n0) : BN;

  __shared__ __nv_bfloat16 sm_x[2][BM * LD];
  __shared__ __nv_bfloat16 sm_w[2][BN * LD];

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

  const uint32_t rx = tid >> 2, cx = (tid & 3u) << 3;
  const uint32_t rw = tid >> 1, cw = (tid & 1u) << 4;
  const bool x_live = rx < rows_rem;
  const bool w_live = rw < cols_rem;
  const uint32_t wm = (sg >> 2) * 32u;
  const uint32_t wn = (sg & 3u) * 32u;

  nc_bf16_mma_load_tile(X, W, sm_x[0], sm_w[0], 0u, row0, n0, rx, cx, x_live, rw, cw, w_live, a);
  __syncthreads();

  uint32_t stage = 0u;
  for (uint32_t k0 = 0u; k0 < a.K; k0 += BK) {
    const uint32_t next_k = k0 + BK;
    const uint32_t next_st = stage ^ 1u;
    if (next_k < a.K) {
      nc_bf16_mma_load_tile(X, W, sm_x[next_st], sm_w[next_st], next_k, row0, n0, rx, cx, x_live, rw, cw, w_live, a);
    }
    const __nv_bfloat16* sx = sm_x[stage];
    const __nv_bfloat16* sw = sm_w[stage];
#pragma unroll
    for (uint32_t kk = 0u; kk < BK; kk += 16u) {
      uint32_t b0[4], b1[4];
#pragma unroll
      for (uint32_t nt = 0u; nt < 4u; ++nt) {
        b0[nt] = *reinterpret_cast<const uint32_t*>(sw + (wn + nt * 8u + gq) * LD + kk + 2u * tl);
        b1[nt] = *reinterpret_cast<const uint32_t*>(sw + (wn + nt * 8u + gq) * LD + kk + 8u + 2u * tl);
      }
#pragma unroll
      for (uint32_t mt = 0u; mt < 2u; ++mt) {
        const uint32_t r_m = wm + mt * 16u;
        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(sx + (r_m + gq) * LD + kk + 2u * tl);
        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(sx + (r_m + gq + 8u) * LD + kk + 2u * tl);
        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(sx + (r_m + gq) * LD + kk + 8u + 2u * tl);
        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(sx + (r_m + gq + 8u) * LD + kk + 8u + 2u * tl);
        nc_mma_m16n8k16_bf16(acc[mt][0], a0, a1, a2, a3, b0[0], b1[0]);
        nc_mma_m16n8k16_bf16(acc[mt][1], a0, a1, a2, a3, b0[1], b1[1]);
        nc_mma_m16n8k16_bf16(acc[mt][2], a0, a1, a2, a3, b0[2], b1[2]);
        nc_mma_m16n8k16_bf16(acc[mt][3], a0, a1, a2, a3, b0[3], b1[3]);
      }
    }
    if (next_k < a.K) __syncthreads();
    stage = next_st;
  }

  OutT* Yo = Y + static_cast<uint64_t>(row0) * a.y_stride + n0;
#pragma unroll
  for (uint32_t mt = 0u; mt < 2u; ++mt) {
    const uint32_t ra = wm + mt * 16u + gq, rb = ra + 8u;
#pragma unroll
    for (uint32_t nt = 0u; nt < 4u; ++nt) {
      const uint32_t c0 = wn + nt * 8u + 2u * tl;
      if (ra < rows_rem) {
        if (c0 + 0u < cols_rem) {
          float v = acc[mt][nt][0];
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Yo[static_cast<uint64_t>(ra) * a.y_stride + c0 + 0u] = nc_cast_out<OutT>(v);
        }
        if (c0 + 1u < cols_rem) {
          float v = acc[mt][nt][1];
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Yo[static_cast<uint64_t>(ra) * a.y_stride + c0 + 1u] = nc_cast_out<OutT>(v);
        }
      }
      if (rb < rows_rem) {
        if (c0 + 0u < cols_rem) {
          float v = acc[mt][nt][2];
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Yo[static_cast<uint64_t>(rb) * a.y_stride + c0 + 0u] = nc_cast_out<OutT>(v);
        }
        if (c0 + 1u < cols_rem) {
          float v = acc[mt][nt][3];
          if (a.clamp_scale > 0.0f) v = nc_clamped_relu2(v, a.clamp_scale);
          Yo[static_cast<uint64_t>(rb) * a.y_stride + c0 + 1u] = nc_cast_out<OutT>(v);
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_mma_bf16(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y, DenseArgs a) {
  nc_bf16_mma_impl<__nv_bfloat16>(X, W, Y, a);
}

extern "C" __global__ void __launch_bounds__(256) nc_bf16_mma_f32(
    const __nv_bfloat16* __restrict__ X, const __nv_bfloat16* __restrict__ W,
    float* __restrict__ Y, DenseArgs a) {
  nc_bf16_mma_impl<float>(X, W, Y, a);
}
