// Rank-16/128 blocked LDLQ error propagation and simdgroup_matrix FP32 GEMM for Hessian refit.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct TfExl3qLdlqArgs {
  uint k;         // Full K dimension (row stride of U and A).
  uint n;         // Full N dimension (row stride of T, W_orig, W_hat, B, C).
  uint block_k;   // Current strip/superblock start row (multiple of 16 or 128).
  uint hat_row;   // Row offset in w_hat (block_k for full [K, N]).
  uint row_start; // First row to update in [row_start, block_k).
  uint _pad[3];
};

// Tiled 32x32 LDLQ rank-16 update: T[row_start..block_k] += U * (W_orig - W_hat).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 32u;
  const uint r_base = a.row_start + tg.y * 32u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  threadgroup float d_tile[16][32];
  threadgroup float u_tile[32][17];

  const uint col = c_base + lane;
  const bool col_ok = col < a.n;
  for (uint i = 0u; i < 2u; ++i) {
    const uint m = sg + i * 8u;
    const float wv = col_ok ? w_orig[ulong(a.block_k + m) * ulong(a.n) + col] : 0.0f;
    const float hv = col_ok ? w_hat[ulong(a.hat_row + m) * ulong(a.n) + col] : 0.0f;
    d_tile[m][lane] = wv - hv;
  }

  const uint u_m = lane & 15u;
  const uint u_half = lane >> 4;
  for (uint i = 0u; i < 2u; ++i) {
    const uint r_loc = sg * 4u + i * 2u + u_half;
    const uint r = r_base + r_loc;
    u_tile[r_loc][u_m] = (r < a.block_k) ? u_mat[ulong(r) * ulong(a.k) + ulong(a.block_k + u_m)] : 0.0f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const uint r0 = sg * 4u;
  #pragma unroll
  for (uint m = 0u; m < 16u; ++m) {
    const float d = d_tile[m][lane];
    acc0 = fma(u_tile[r0 + 0u][m], d, acc0);
    acc1 = fma(u_tile[r0 + 1u][m], d, acc1);
    acc2 = fma(u_tile[r0 + 2u][m], d, acc2);
    acc3 = fma(u_tile[r0 + 3u][m], d, acc3);
  }

  if (col_ok) {
    if (r_base + r0 + 0u < a.block_k) t_mat[ulong(r_base + r0 + 0u) * ulong(a.n) + col] += acc0;
    if (r_base + r0 + 1u < a.block_k) t_mat[ulong(r_base + r0 + 1u) * ulong(a.n) + col] += acc1;
    if (r_base + r0 + 2u < a.block_k) t_mat[ulong(r_base + r0 + 2u) * ulong(a.n) + col] += acc2;
    if (r_base + r0 + 3u < a.block_k) t_mat[ulong(r_base + r0 + 3u) * ulong(a.n) + col] += acc3;
  }
}

// Blocked 64x64 simdgroup_matrix rank-128 LDLQ update: T[0..block_k] += U[:, bk..bk+128] @ (W_orig - W_hat).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update_128(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  threadgroup float u_tile[64 * 20];
  threadgroup float d_tile[16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  for (uint i = 0u; i < 4u; ++i) {
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_load(acc[i][j], t_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }

  const uint u_row0 = tid >> 4;
  const uint u_col = tid & 15u;
  const uint d_row0 = tid >> 6;
  const uint d_col = tid & 63u;

  for (uint kk = 0u; kk < 128u; kk += 16u) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint rl = i * 16u + u_row0;
      u_tile[rl * 20u + u_col] = u_mat[ulong(r_base + rl) * ulong(a.k) + ulong(a.block_k + kk + u_col)];
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint ml = i * 4u + d_row0;
      const ulong idx = ulong(a.block_k + kk + ml) * ulong(a.n) + ulong(c_base + d_col);
      d_tile[ml * 68u + d_col] = w_orig[idx] - w_hat[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], u_tile + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], d_tile + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 4u; ++i) {
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_store(acc[i][j], t_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }
}

// Blocked 64x64 simdgroup_matrix FP32 GEMM: C[K, N] = A[K, K] @ B[K, N] (K, N multiples of 128).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn(
    const device float* a_mat [[buffer(0)]],
    const device float* b_mat [[buffer(1)]],
    device float* c_mat [[buffer(2)]],
    constant TfExl3qLdlqArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  threadgroup float a_tile[64 * 20];
  threadgroup float b_tile[16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  for (uint i = 0u; i < 4u; ++i) {
    for (uint j = 0u; j < 2u; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint a_row0 = tid >> 4;
  const uint a_col = tid & 15u;
  const uint b_row0 = tid >> 6;
  const uint b_col = tid & 63u;

  for (uint kk = 0u; kk < a.k; kk += 16u) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint rl = i * 16u + a_row0;
      a_tile[rl * 20u + a_col] = a_mat[ulong(r_base + rl) * ulong(a.k) + ulong(kk + a_col)];
    }
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint ml = i * 4u + b_row0;
      b_tile[ml * 68u + b_col] = b_mat[ulong(kk + ml) * ulong(a.n) + ulong(c_base + b_col)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b_tile + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 4u; ++i) {
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_store(acc[i][j], c_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }
}

// Fused dual 64x32 simdgroup_matrix FP32 GEMM: C0 = A @ B0 and C1 = A @ B1 (reads A once).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 32u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  threadgroup float a_tile[64 * 20];
  threadgroup float b0_tile[16 * 36];
  threadgroup float b1_tile[16 * 36];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 8u;

  simdgroup_float8x8 acc0[4];
  simdgroup_float8x8 acc1[4];
  for (uint i = 0u; i < 4u; ++i) {
    acc0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint a_row0 = tid >> 4;
  const uint a_col = tid & 15u;
  const uint b_row0 = tid >> 5;
  const uint b_col = tid & 31u;

  for (uint kk = 0u; kk < a.k; kk += 16u) {
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      const uint rl = i * 16u + a_row0;
      a_tile[rl * 20u + a_col] = a_mat[ulong(r_base + rl) * ulong(a.k) + ulong(kk + a_col)];
    }
    #pragma unroll
    for (uint i = 0u; i < 2u; ++i) {
      const uint ml = i * 8u + b_row0;
      const ulong bidx = ulong(kk + ml) * ulong(a.n) + ulong(c_base + b_col);
      b0_tile[ml * 36u + b_col] = b0_mat[bidx];
      b1_tile[ml * 36u + b_col] = b1_mat[bidx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b0_f;
      simdgroup_float8x8 b1_f;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile + (sg_r + i * 8u) * 20u + k0, 20ul);
      simdgroup_load(b0_f, b0_tile + k0 * 36u + sg_c, 36ul);
      simdgroup_load(b1_f, b1_tile + k0 * 36u + sg_c, 36ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        simdgroup_multiply_accumulate(acc0[i], a_f[i], b0_f, acc0[i]);
        simdgroup_multiply_accumulate(acc1[i], a_f[i], b1_f, acc1[i]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  for (uint i = 0u; i < 4u; ++i) {
    const ulong off = ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c);
    simdgroup_store(acc0[i], c0_mat + off, ulong(a.n));
    simdgroup_store(acc1[i], c1_mat + off, ulong(a.n));
  }
}
