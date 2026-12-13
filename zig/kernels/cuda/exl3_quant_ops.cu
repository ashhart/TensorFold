// CUDA EXL3 quantizer matrix operators: codebook LUT, 128-pt FWHT, blocked LDLQ updates, and dual refit SGEMM.
#include "exl3_quant_common.cuh"

__device__ __forceinline__ void tf_exl3q_hadamard128(float (&v)[4], uint32_t lane) {
  #pragma unroll
  for (uint32_t d = 1u; d < 32u; d <<= 1) {
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const float peer = __shfl_xor_sync(0xFFFFFFFFu, v[j], d);
      v[j] = (lane & d) ? (peer - v[j]) : (v[j] + peer);
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b;
  v[1] = a - b;
  v[2] = c + d;
  v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g;
  v[1] = f + h;
  v[2] = e - g;
  v[3] = f - h;
}

__device__ __forceinline__ float tf_exl3q_pre_scale(float v, const float* scale, uint32_t idx, uint32_t mode) {
  if (mode == 1u) return v * scale[idx];
  if (mode == 2u) {
    const float s = scale[idx];
    return (s != 0.0f) ? (v / s) : 0.0f;
  }
  return v;
}

__device__ __forceinline__ float tf_exl3q_post_scale(float v, const float* scale, uint32_t idx, uint32_t mode) {
  return (mode == 3u) ? (v * scale[idx]) : v;
}

// Builds the 65,536-entry FP32 codebook LUT (0 = inst3, 1 = mcg, 2 = mul1). Grid: (256, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void tf_exl3q_build_lut(float* __restrict__ lut, uint32_t codebook) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < 65536u) {
    lut[tid] = __half2float(tf_exl3q_value(static_cast<uint16_t>(tid), codebook));
  }
}

// Batched 128-pt FWHT along columns (stride 1). Grid: (N / 128, (K + 7) / 8, 1), Block: (256, 1, 1). Safe in-place.
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_fwht_rows(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ scale,
    TfExl3qFwhtArgs a) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t row = blockIdx.y * 8u + warp;
  const uint32_t base = blockIdx.x * 128u;
  if (row >= a.k || base + 128u > a.n) return;
  const uint64_t row_off = static_cast<uint64_t>(row) * static_cast<uint64_t>(a.n);
  float v[4];
  #pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t col = base + lane + 32u * j;
    v[j] = tf_exl3q_pre_scale(src[row_off + col], scale, col, a.scale_mode);
  }
  tf_exl3q_hadamard128(v, lane);
  #pragma unroll
  for (uint32_t j = 0u; j < 4u; ++j) {
    const uint32_t col = base + lane + 32u * j;
    dst[row_off + col] = tf_exl3q_post_scale(v[j] * 0.08838834764831845f, scale, col, a.scale_mode);
  }
}

// Batched 128-pt FWHT along rows (stride N), 128x32 tile. Grid: ((N + 31) / 32, K / 128, 1), Block: (256, 1, 1).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_fwht_cols(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ scale,
    TfExl3qFwhtArgs a) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t col_base = blockIdx.x * 32u;
  const uint32_t row_base = blockIdx.y * 128u;
  if (row_base + 128u > a.k || col_base >= a.n) return;

  __shared__ float tile[32][129];
  const uint32_t col = col_base + lane;
  const bool col_ok = col < a.n;
  #pragma unroll
  for (uint32_t i = 0u; i < 16u; ++i) {
    const uint32_t r = warp + i * 8u;
    float val = col_ok ? src[static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(a.n) + col] : 0.0f;
    tile[lane][r] = tf_exl3q_pre_scale(val, scale, row_base + r, a.scale_mode);
  }
  __syncthreads();

  #pragma unroll
  for (uint32_t m = 0u; m < 4u; ++m) {
    const uint32_t cc = warp + m * 8u;
    if (col_base + cc < a.n) {
      float v[4];
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) v[j] = tile[cc][lane + 32u * j];
      tf_exl3q_hadamard128(v, lane);
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t r = lane + 32u * j;
        tile[cc][r] = tf_exl3q_post_scale(v[j] * 0.08838834764831845f, scale, row_base + r, a.scale_mode);
      }
    }
  }
  __syncthreads();

  if (col_ok) {
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
      const uint32_t r = warp + i * 8u;
      dst[static_cast<uint64_t>(row_base + r) * static_cast<uint64_t>(a.n) + col] = tile[lane][r];
    }
  }
}

// Tiled 32x32 LDLQ rank-16 update: T[row_start..block_k] += U[:, bk..bk+16] @ (W_orig - W_hat).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_ldlq_update(
    float* __restrict__ t_mat,
    const float* __restrict__ u_mat,
    const float* __restrict__ w_orig,
    const float* __restrict__ w_hat,
    TfExl3qLdlqArgs a) {
  const uint32_t lane = threadIdx.x & 31u;
  const uint32_t warp = threadIdx.x >> 5;
  const uint32_t c_base = blockIdx.x * 32u;
  const uint32_t r_base = a.row_start + blockIdx.y * 32u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  __shared__ float d_tile[16][33];
  __shared__ float u_tile[32][17];

  const uint32_t col = c_base + lane;
  const bool col_ok = col < a.n;
  #pragma unroll
  for (uint32_t i = 0u; i < 2u; ++i) {
    const uint32_t m = warp + i * 8u;
    const float wv = col_ok ? w_orig[static_cast<uint64_t>(a.block_k + m) * static_cast<uint64_t>(a.n) + col] : 0.0f;
    const float hv = col_ok ? w_hat[static_cast<uint64_t>(a.hat_row + m) * static_cast<uint64_t>(a.n) + col] : 0.0f;
    d_tile[m][lane] = wv - hv;
  }

  const uint32_t u_m = lane & 15u;
  const uint32_t u_half = lane >> 4;
  #pragma unroll
  for (uint32_t i = 0u; i < 2u; ++i) {
    const uint32_t r_loc = warp * 4u + i * 2u + u_half;
    const uint32_t r = r_base + r_loc;
    u_tile[r_loc][u_m] = (r < a.block_k)
        ? u_mat[static_cast<uint64_t>(r) * static_cast<uint64_t>(a.k) + static_cast<uint64_t>(a.block_k + u_m)]
        : 0.0f;
  }
  __syncthreads();

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint32_t r0 = warp * 4u;
  #pragma unroll
  for (uint32_t m = 0u; m < 16u; ++m) {
    const float d = d_tile[m][lane];
    acc0 = fmaf(u_tile[r0 + 0u][m], d, acc0);
    acc1 = fmaf(u_tile[r0 + 1u][m], d, acc1);
    acc2 = fmaf(u_tile[r0 + 2u][m], d, acc2);
    acc3 = fmaf(u_tile[r0 + 3u][m], d, acc3);
  }
  if (col_ok) {
    if (r_base + r0 + 0u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 0u) * static_cast<uint64_t>(a.n) + col] += acc0;
    if (r_base + r0 + 1u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 1u) * static_cast<uint64_t>(a.n) + col] += acc1;
    if (r_base + r0 + 2u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 2u) * static_cast<uint64_t>(a.n) + col] += acc2;
    if (r_base + r0 + 3u < a.block_k) t_mat[static_cast<uint64_t>(r_base + r0 + 3u) * static_cast<uint64_t>(a.n) + col] += acc3;
  }
}

// Blocked 64x64 register-tiled FP32 rank-128 LDLQ update: T[0..block_k] += U[:, bk..bk+128] @ (W_orig - W_hat).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_ldlq_update_128(
    float* __restrict__ t_mat,
    const float* __restrict__ u_mat,
    const float* __restrict__ w_orig,
    const float* __restrict__ w_hat,
    TfExl3qLdlqArgs a) {
  const uint32_t tid = threadIdx.x;
  const uint32_t c_base = blockIdx.x * 64u;
  const uint32_t r_base = blockIdx.y * 64u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  __shared__ float u_tile[16][65];
  __shared__ float d_tile[16][65];

  const uint32_t ty = tid >> 4;
  const uint32_t tx = tid & 15u;
  float acc[4][4];
  #pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r_base + ty * 4u + i;
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
      const uint32_t c = c_base + tx * 4u + j;
      acc[i][j] = (r < a.block_k && c < a.n) ? t_mat[static_cast<uint64_t>(r) * static_cast<uint64_t>(a.n) + c] : 0.0f;
    }
  }

  const uint32_t u_row0 = tid >> 4;
  const uint32_t u_col = tid & 15u;
  const uint32_t d_row0 = tid >> 6;
  const uint32_t d_col = tid & 63u;

  for (uint32_t kk = 0u; kk < 128u; kk += 16u) {
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t rl = i * 16u + u_row0;
      const uint32_t r = r_base + rl;
      u_tile[u_col][rl] = (r < a.block_k)
          ? u_mat[static_cast<uint64_t>(r) * static_cast<uint64_t>(a.k) + static_cast<uint64_t>(a.block_k + kk + u_col)]
          : 0.0f;
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t ml = i * 4u + d_row0;
      const uint32_t c = c_base + d_col;
      if (c < a.n) {
        const uint64_t idx = static_cast<uint64_t>(a.block_k + kk + ml) * static_cast<uint64_t>(a.n) + c;
        d_tile[ml][d_col] = w_orig[idx] - w_hat[idx];
      } else {
        d_tile[ml][d_col] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t m = 0u; m < 16u; ++m) {
      float uv[4];
      float dv[4];
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) uv[i] = u_tile[m][ty * 4u + i];
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) dv[j] = d_tile[m][tx * 4u + j];
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          acc[i][j] = fmaf(uv[i], dv[j], acc[i][j]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r_base + ty * 4u + i;
    if (r < a.block_k) {
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = c_base + tx * 4u + j;
        if (c < a.n) t_mat[static_cast<uint64_t>(r) * static_cast<uint64_t>(a.n) + c] = acc[i][j];
      }
    }
  }
}

// Fused dual 64x64 register-tiled FP32 GEMM: C0 = A @ B0 and C1 = A @ B1 (reads A once per tile).
extern "C" __global__ void __launch_bounds__(256) tf_exl3q_sgemm_nn_pair(
    const float* __restrict__ a_mat,
    const float* __restrict__ b0_mat,
    const float* __restrict__ b1_mat,
    float* __restrict__ c0_mat,
    float* __restrict__ c1_mat,
    TfExl3qLdlqArgs a) {
  const uint32_t tid = threadIdx.x;
  const uint32_t c_base = blockIdx.x * 64u;
  const uint32_t r_base = blockIdx.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  __shared__ float a_tile[16][65];
  __shared__ float b0_tile[16][65];
  __shared__ float b1_tile[16][65];

  const uint32_t ty = tid >> 4;
  const uint32_t tx = tid & 15u;
  float acc0[4][4] = {{0.0f}};
  float acc1[4][4] = {{0.0f}};

  const uint32_t a_row0 = tid >> 4;
  const uint32_t a_col = tid & 15u;
  const uint32_t b_row0 = tid >> 6;
  const uint32_t b_col = tid & 63u;

  for (uint32_t kk = 0u; kk < a.k; kk += 16u) {
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t rl = i * 16u + a_row0;
      const uint32_t r = r_base + rl;
      a_tile[a_col][rl] = (r < a.k) ? a_mat[static_cast<uint64_t>(r) * static_cast<uint64_t>(a.k) + static_cast<uint64_t>(kk + a_col)] : 0.0f;
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
      const uint32_t ml = i * 4u + b_row0;
      const uint32_t c = c_base + b_col;
      if (c < a.n) {
        const uint64_t idx = static_cast<uint64_t>(kk + ml) * static_cast<uint64_t>(a.n) + c;
        b0_tile[ml][b_col] = b0_mat[idx];
        b1_tile[ml][b_col] = b1_mat[idx];
      } else {
        b0_tile[ml][b_col] = 0.0f;
        b1_tile[ml][b_col] = 0.0f;
      }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t m = 0u; m < 16u; ++m) {
      float av[4];
      float b0v[4];
      float b1v[4];
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) av[i] = a_tile[m][ty * 4u + i];
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        b0v[j] = b0_tile[m][tx * 4u + j];
        b1v[j] = b1_tile[m][tx * 4u + j];
      }
      #pragma unroll
      for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
          acc0[i][j] = fmaf(av[i], b0v[j], acc0[i][j]);
          acc1[i][j] = fmaf(av[i], b1v[j], acc1[i][j]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (uint32_t i = 0u; i < 4u; ++i) {
    const uint32_t r = r_base + ty * 4u + i;
    if (r < a.k) {
      #pragma unroll
      for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t c = c_base + tx * 4u + j;
        if (c < a.n) {
          const uint64_t idx = static_cast<uint64_t>(r) * static_cast<uint64_t>(a.n) + c;
          c0_mat[idx] = acc0[i][j];
          c1_mat[idx] = acc1[i][j];
        }
      }
    }
  }
}
