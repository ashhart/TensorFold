// Rank-16/128 blocked LDLQ error propagation, Metal 3/4 NAX GEMMs, Gram W*W^T, and GPU refit/utility kernels.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

struct TfExl3qLdlqArgs {
  uint k;         // Full K dimension (row stride of U and A).
  uint n;         // Full N dimension (row stride of T, W_orig, W_hat, B, C).
  uint block_k;   // Current strip/superblock start row (multiple of 16 or 128).
  uint hat_row;   // Row offset in w_hat (block_k for full [K, N]).
  uint row_start; // First row to update in [row_start, block_k).
  uint _pad[3];
};

struct TfExl3qRefitArgs {
  uint k;         // Padded K dimension (row count / row stride).
  uint n;         // Padded N dimension (col count / row stride).
  uint k_orig;    // Unpadded K dimension (for Frobenius/SNR sums).
  uint n_orig;    // Unpadded N dimension.
  uint write_hat; // Flags (bit 0: has_hessian / scale_hw_hat / invert / copy_to_t).
  uint _pad[3];
};

struct TfExl3qGsearchMseArgs {
  uint n_cands;  // Number of candidate g scales.
  uint n_groups; // Number of 128-column groups in this chunk.
  uint m_per_g;  // Sampled 16x16 tiles per group.
  uint n_samp;   // Total sampled columns = n_groups * m_per_g * 16.
  uint _pad[4];
};

// Knuth TwoSum compensated addition for 48-bit accuracy in FP32 reductions (valid under Metal safe math).
inline void tf_exl3q_dd_add(thread float& hi, thread float& lo, float x) {
  const float s = hi + x;
  const float v = s - hi;
  const float e = (hi - (s - v)) + (x - v);
  hi = s;
  lo += e;
}

inline void tf_exl3q_dd_add_pair(thread float& hi, thread float& lo, float x_hi, float x_lo) {
  tf_exl3q_dd_add(hi, lo, x_hi);
  lo += x_lo;
}

// Tiled 32x32 simdgroup_matrix rank-16 LDLQ update: T[row_start..block_k] += U * (W_orig - W_hat).
// Grid: ((n + 31) / 32, (span + 31) / 32, 1), TG = 256. Handles partial rows (r < block_k) and cols (c < n).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 32u;
  const uint r_base = a.row_start + tg.y * 32u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  threadgroup float u_tile[32 * 20];
  threadgroup float d_tile[16 * 36];
  threadgroup float tail_buf[8 * 64];

  // Threads 0..127 load U[r_base..r_base+32, block_k..block_k+16] (128 float4s).
  // Threads 128..255 load D = W_orig - W_hat [16, 32] (128 float4s) in parallel.
  if (tid < 128u) {
    const uint ur = tid >> 2;
    const uint uc = (tid & 3u) << 2;
    const uint r = r_base + ur;
    float4 uv = float4(0.0f);
    if (r < a.block_k) {
      if (((a.k & 3u) == 0u) && ((a.block_k & 3u) == 0u)) {
        uv = *(const device float4*)(u_mat + ulong(r) * ulong(a.k) + ulong(a.block_k + uc));
      } else {
        const ulong base = ulong(r) * ulong(a.k) + ulong(a.block_k + uc);
        uv = float4(u_mat[base + 0u], u_mat[base + 1u], u_mat[base + 2u], u_mat[base + 3u]);
      }
    }
    *(threadgroup float4*)(u_tile + ur * 20u + uc) = uv;
  } else {
    const uint dt = tid - 128u;
    const uint dr = dt >> 3;
    const uint dc = (dt & 7u) << 2;
    const uint col = c_base + dc;
    float4 dv = float4(0.0f);
    if ((col + 4u <= a.n) && ((a.n & 3u) == 0u)) {
      const ulong w_off = ulong(a.block_k + dr) * ulong(a.n) + ulong(col);
      const ulong h_off = ulong(a.hat_row + dr) * ulong(a.n) + ulong(col);
      dv = *(const device float4*)(w_orig + w_off) - *(const device float4*)(w_hat + h_off);
    } else {
      const ulong w_row = ulong(a.block_k + dr) * ulong(a.n);
      const ulong h_row = ulong(a.hat_row + dr) * ulong(a.n);
      if (col + 0u < a.n) dv.x = w_orig[w_row + col + 0u] - w_hat[h_row + col + 0u];
      if (col + 1u < a.n) dv.y = w_orig[w_row + col + 1u] - w_hat[h_row + col + 1u];
      if (col + 2u < a.n) dv.z = w_orig[w_row + col + 2u] - w_hat[h_row + col + 2u];
      if (col + 3u < a.n) dv.w = w_orig[w_row + col + 3u] - w_hat[h_row + col + 3u];
    }
    *(threadgroup float4*)(d_tile + dr * 36u + dc) = dv;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // 8 simdgroups tile 32x32 as 4 row bands of 8 x 2 col bands of 16 (two 8x8 tiles per simdgroup).
  const uint sg_r = (sg >> 1) * 8u;
  const uint sg_c = (sg & 1u) * 16u;
  if (r_base + sg_r >= a.block_k || c_base + sg_c >= a.n) return;

  const bool r_full = (r_base + sg_r + 8u) <= a.block_k;
  const bool full0 = r_full && ((c_base + sg_c + 8u) <= a.n);
  const bool full1 = r_full && ((c_base + sg_c + 16u) <= a.n);

  simdgroup_float8x8 acc0;
  simdgroup_float8x8 acc1;
  if (full0) {
    simdgroup_load(acc0, t_mat + ulong(r_base + sg_r) * ulong(a.n) + ulong(c_base + sg_c), ulong(a.n));
  } else {
    acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  if (full1) {
    simdgroup_load(acc1, t_mat + ulong(r_base + sg_r) * ulong(a.n) + ulong(c_base + sg_c + 8u), ulong(a.n));
  } else {
    acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  #pragma unroll
  for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
    simdgroup_float8x8 af, b0, b1;
    simdgroup_load(af, u_tile + sg_r * 20u + k0, 20ul);
    simdgroup_load(b0, d_tile + k0 * 36u + sg_c, 36ul);
    simdgroup_load(b1, d_tile + k0 * 36u + sg_c + 8u, 36ul);
    simdgroup_multiply_accumulate(acc0, af, b0, acc0);
    simdgroup_multiply_accumulate(acc1, af, b1, acc1);
  }

  if (full0) {
    simdgroup_store(acc0, t_mat + ulong(r_base + sg_r) * ulong(a.n) + ulong(c_base + sg_c), ulong(a.n));
  } else {
    threadgroup float* tb = tail_buf + sg * 64u;
    simdgroup_store(acc0, tb, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = 0u; e < 2u; ++e) {
      const uint idx = lane + e * 32u;
      const uint r = r_base + sg_r + (idx >> 3);
      const uint c = c_base + sg_c + (idx & 7u);
      if (r < a.block_k && c < a.n) t_mat[ulong(r) * ulong(a.n) + ulong(c)] += tb[idx];
    }
  }

  if (full1) {
    simdgroup_store(acc1, t_mat + ulong(r_base + sg_r) * ulong(a.n) + ulong(c_base + sg_c + 8u), ulong(a.n));
  } else if (c_base + sg_c + 8u < a.n) {
    threadgroup float* tb = tail_buf + sg * 64u;
    simdgroup_store(acc1, tb, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint e = 0u; e < 2u; ++e) {
      const uint idx = lane + e * 32u;
      const uint r = r_base + sg_r + (idx >> 3);
      const uint c = c_base + sg_c + 8u + (idx & 7u);
      if (r < a.block_k && c < a.n) t_mat[ulong(r) * ulong(a.n) + ulong(c)] += tb[idx];
    }
  }
}

// Double-buffered float4 64x64 simdgroup_matrix rank-128 LDLQ update (K, N multiples of 128).
// Computes T[0..block_k] += U[:, bk..bk+128] @ (W_orig[bk..bk+128] - W_hat[hat_row..hat_row+128]).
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

  threadgroup float u_tile[2][64 * 20];
  threadgroup float d_tile[2][16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_load(acc[i][j], t_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }

  const uint u_row = tid >> 2;
  const uint u_col = (tid & 3u) << 2;
  const uint d_row = tid >> 4;
  const uint d_col = (tid & 15u) << 2;

  // Prologue: load stage 0 (kk = 0) into buffer 0.
  *(threadgroup float4*)(u_tile[0] + u_row * 20u + u_col) =
      *(const device float4*)(u_mat + ulong(r_base + u_row) * ulong(a.k) + ulong(a.block_k + u_col));
  {
    const ulong w_idx = ulong(a.block_k + d_row) * ulong(a.n) + ulong(c_base + d_col);
    const ulong h_idx = ulong(a.hat_row + d_row) * ulong(a.n) + ulong(c_base + d_col);
    *(threadgroup float4*)(d_tile[0] + d_row * 68u + d_col) =
        *(const device float4*)(w_orig + w_idx) - *(const device float4*)(w_hat + h_idx);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint stage = 0u; stage < 8u; ++stage) {
    const uint cur = stage & 1u;
    const uint nxt = cur ^ 1u;
    if (stage + 1u < 8u) {
      const uint kk_next = (stage + 1u) << 4;
      *(threadgroup float4*)(u_tile[nxt] + u_row * 20u + u_col) =
          *(const device float4*)(u_mat + ulong(r_base + u_row) * ulong(a.k) + ulong(a.block_k + kk_next + u_col));
      const ulong w_idx = ulong(a.block_k + kk_next + d_row) * ulong(a.n) + ulong(c_base + d_col);
      const ulong h_idx = ulong(a.hat_row + kk_next + d_row) * ulong(a.n) + ulong(c_base + d_col);
      *(threadgroup float4*)(d_tile[nxt] + d_row * 68u + d_col) =
          *(const device float4*)(w_orig + w_idx) - *(const device float4*)(w_hat + h_idx);
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], u_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], d_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
        }
      }
    }
    if (stage + 1u < 8u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_store(acc[i][j], t_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }
}

// Double-buffered float4 64x64 simdgroup_matrix FP32 GEMM: C[K, N] = A[K, K] @ B[K, N] (K, N multiples of 128).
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

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b_tile[2][16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint a_row = tid >> 2;
  const uint a_col = (tid & 3u) << 2;
  const uint b_row = tid >> 4;
  const uint b_col = (tid & 15u) << 2;
  const uint n_steps = a.k >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + a_row * 20u + a_col) =
      *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(a_col));
  *(threadgroup float4*)(b_tile[0] + b_row * 68u + b_col) =
      *(const device float4*)(b_mat + ulong(b_row) * ulong(a.n) + ulong(c_base + b_col));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + a_row * 20u + a_col) =
          *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(kk_next + a_col));
      *(threadgroup float4*)(b_tile[nxt] + b_row * 68u + b_col) =
          *(const device float4*)(b_mat + ulong(kk_next + b_row) * ulong(a.n) + ulong(c_base + b_col));
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
        }
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      simdgroup_store(acc[i][j], c_mat + ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u), ulong(a.n));
    }
  }
}

// Double-buffered float4 fused dual 64x32 simdgroup_matrix FP32 GEMM: C0 = A @ B0, C1 = A @ B1.
// Grid: (n / 32, k / 64, 1), TG = 256.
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

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b0_tile[2][16 * 36];
  threadgroup float b1_tile[2][16 * 36];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 8u;

  simdgroup_float8x8 acc0[4];
  simdgroup_float8x8 acc1[4];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    acc0[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc1[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  const uint a_row = tid >> 2;
  const uint a_col = (tid & 3u) << 2;
  const uint b_row = (tid & 127u) >> 3;
  const uint b_col = (tid & 7u) << 2;
  const uint n_steps = a.k >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + a_row * 20u + a_col) =
      *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(a_col));
  if (tid < 128u) {
    *(threadgroup float4*)(b0_tile[0] + b_row * 36u + b_col) =
        *(const device float4*)(b0_mat + ulong(b_row) * ulong(a.n) + ulong(c_base + b_col));
  } else {
    *(threadgroup float4*)(b1_tile[0] + b_row * 36u + b_col) =
        *(const device float4*)(b1_mat + ulong(b_row) * ulong(a.n) + ulong(c_base + b_col));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + a_row * 20u + a_col) =
          *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(kk_next + a_col));
      const ulong bidx = ulong(kk_next + b_row) * ulong(a.n) + ulong(c_base + b_col);
      if (tid < 128u) {
        *(threadgroup float4*)(b0_tile[nxt] + b_row * 36u + b_col) = *(const device float4*)(b0_mat + bidx);
      } else {
        *(threadgroup float4*)(b1_tile[nxt] + b_row * 36u + b_col) = *(const device float4*)(b1_mat + bidx);
      }
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b0_f;
      simdgroup_float8x8 b1_f;
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      simdgroup_load(b0_f, b0_tile[cur] + k0 * 36u + sg_c, 36ul);
      simdgroup_load(b1_f, b1_tile[cur] + k0 * 36u + sg_c, 36ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        simdgroup_multiply_accumulate(acc0[i], a_f[i], b0_f, acc0[i]);
        simdgroup_multiply_accumulate(acc1[i], a_f[i], b1_f, acc1[i]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    const ulong off = ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c);
    simdgroup_store(acc0[i], c0_mat + off, ulong(a.n));
    simdgroup_store(acc1[i], c1_mat + off, ulong(a.n));
  }
}

// Double-buffered float4 fused dual 64x64 simdgroup_matrix FP32 GEMM: C0 = A @ B0, C1 = A @ B1.
// Reads A once per 64 output columns (halves A DRAM traffic vs 64x32). Grid: (n / 64, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair_64x64(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b0_tile[2][16 * 68];
  threadgroup float b1_tile[2][16 * 68];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc0[4][2];
  simdgroup_float8x8 acc1[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      acc0[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      acc1[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint a_row = tid >> 2;
  const uint a_col = (tid & 3u) << 2;
  const uint b_row = tid >> 4;
  const uint b_col = (tid & 15u) << 2;
  const uint n_steps = a.k >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + a_row * 20u + a_col) =
      *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(a_col));
  {
    const ulong bidx = ulong(b_row) * ulong(a.n) + ulong(c_base + b_col);
    *(threadgroup float4*)(b0_tile[0] + b_row * 68u + b_col) = *(const device float4*)(b0_mat + bidx);
    *(threadgroup float4*)(b1_tile[0] + b_row * 68u + b_col) = *(const device float4*)(b1_mat + bidx);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + a_row * 20u + a_col) =
          *(const device float4*)(a_mat + ulong(r_base + a_row) * ulong(a.k) + ulong(kk_next + a_col));
      const ulong bidx = ulong(kk_next + b_row) * ulong(a.n) + ulong(c_base + b_col);
      *(threadgroup float4*)(b0_tile[nxt] + b_row * 68u + b_col) = *(const device float4*)(b0_mat + bidx);
      *(threadgroup float4*)(b1_tile[nxt] + b_row * 68u + b_col) = *(const device float4*)(b1_mat + bidx);
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b0_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc0[i][j], a_f[i], b_f[j], acc0[i][j]);
      }
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b1_tile[cur] + k0 * 68u + sg_c + j * 8u, 68ul);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc1[i][j], a_f[i], b_f[j], acc1[i][j]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      const ulong off = ulong(r_base + sg_r + i * 8u) * ulong(a.n) + ulong(c_base + sg_c + j * 8u);
      simdgroup_store(acc0[i][j], c0_mat + off, ulong(a.n));
      simdgroup_store(acc1[i][j], c1_mat + off, ulong(a.n));
    }
  }
}

// Symmetric [K, K] Gram matrix G = W_hat @ W_hat^T (K, N multiples of 128).
// Computes upper triangle (tg.x >= tg.y) and mirrors strictly-upper tiles into lower triangle.
// Grid: (k / 64, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gram_wwt(
    const device float* w_mat [[buffer(0)]],
    device float* g_mat [[buffer(1)]],
    constant TfExl3qLdlqArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  if (tg.x < tg.y) return;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.k) return;

  threadgroup float a_tile[2][64 * 20];
  threadgroup float b_tile[2][64 * 20];

  const uint sg_r = (sg >> 2) * 32u;
  const uint sg_c = (sg & 3u) * 16u;

  simdgroup_float8x8 acc[4][2];
  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }

  const uint row = tid >> 2;
  const uint col = (tid & 3u) << 2;
  const uint n_steps = a.n >> 4;
  if (n_steps == 0u) return;

  *(threadgroup float4*)(a_tile[0] + row * 20u + col) =
      *(const device float4*)(w_mat + ulong(r_base + row) * ulong(a.n) + ulong(col));
  *(threadgroup float4*)(b_tile[0] + row * 20u + col) =
      *(const device float4*)(w_mat + ulong(c_base + row) * ulong(a.n) + ulong(col));
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (uint step = 0u; step < n_steps; ++step) {
    const uint cur = step & 1u;
    const uint nxt = cur ^ 1u;
    if (step + 1u < n_steps) {
      const uint kk_next = (step + 1u) << 4;
      *(threadgroup float4*)(a_tile[nxt] + row * 20u + col) =
          *(const device float4*)(w_mat + ulong(r_base + row) * ulong(a.n) + ulong(kk_next + col));
      *(threadgroup float4*)(b_tile[nxt] + row * 20u + col) =
          *(const device float4*)(w_mat + ulong(c_base + row) * ulong(a.n) + ulong(kk_next + col));
    }

    #pragma unroll
    for (uint k0 = 0u; k0 < 16u; k0 += 8u) {
      simdgroup_float8x8 a_f[4];
      simdgroup_float8x8 b_f[2];
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) simdgroup_load(a_f[i], a_tile[cur] + (sg_r + i * 8u) * 20u + k0, 20ul);
      #pragma unroll
      for (uint j = 0u; j < 2u; ++j) simdgroup_load(b_f[j], b_tile[cur] + (sg_c + j * 8u) * 20u + k0, 20ul, ulong2(0, 0), true);
      #pragma unroll
      for (uint i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) simdgroup_multiply_accumulate(acc[i][j], a_f[i], b_f[j], acc[i][j]);
      }
    }
    if (step + 1u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  #pragma unroll
  for (uint i = 0u; i < 4u; ++i) {
    #pragma unroll
    for (uint j = 0u; j < 2u; ++j) {
      const uint rr = r_base + sg_r + i * 8u;
      const uint cc = c_base + sg_c + j * 8u;
      simdgroup_store(acc[i][j], g_mat + ulong(rr) * ulong(a.k) + ulong(cc), ulong(a.k));
      if (tg.x > tg.y) {
        simdgroup_store(acc[i][j], g_mat + ulong(cc) * ulong(a.k) + ulong(rr), ulong(a.k), ulong2(0, 0), true);
      }
    }
  }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)

// Metal 4 NAX 64x64 rank-128 LDLQ update (TG = 256, execution_simdgroups<8>, float x float -> float).
// Computes T[0..block_k, :] += U[:, bk..bk+128] @ (W_orig[bk..bk+128, :] - W_hat[hat_row..hat_row+128, :]).
// Grid: (n / 64, block_k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_ldlq_update_128_nax(
    device float* t_mat [[buffer(0)]],
    const device float* u_mat [[buffer(1)]],
    const device float* w_orig [[buffer(2)]],
    const device float* w_hat [[buffer(3)]],
    constant TfExl3qLdlqArgs& a [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.block_k || c_base >= a.n) return;

  constexpr int BK = 64;
  threadgroup float d_tile[BK * 64];
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tU(
      const_cast<device float*>(u_mat), dextents<int32_t, 2>(int(a.k), int(a.k)));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tT(
      t_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tD(
      d_tile, dextents<int32_t, 2>(64, BK));

  constexpr auto desc = matmul2d_descriptor(
      64, 64, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sU0 = tU.slice<BK, 64>(int(a.block_k), int(r_base));
  auto sT = tT.slice<64, 64>(int(c_base), int(r_base));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sU0), decltype(tD), float>();
  acc.load(sT);

  const uint d_row0 = tid >> 4;
  const uint d_col = (tid & 15u) << 2;
  for (uint kk = 0u; kk < 128u; kk += uint(BK)) {
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
      const uint dr = d_row0 + s * 16u;
      const ulong w_idx = ulong(a.block_k + kk + dr) * ulong(a.n) + ulong(c_base + d_col);
      const ulong h_idx = ulong(a.hat_row + kk + dr) * ulong(a.n) + ulong(c_base + d_col);
      *(threadgroup float4*)(d_tile + dr * 64u + d_col) =
          *(const device float4*)(w_orig + w_idx) - *(const device float4*)(w_hat + h_idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sU = tU.slice<BK, 64>(int(a.block_k + kk), int(r_base));
    op.run(sU, tD, acc);
    if (kk == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  acc.store(sT);
}

// Metal 4 NAX 64x64 dual GEMM: C0 = A @ B0, C1 = A @ B1 (TG = 256, execution_simdgroups<8>).
// Loads A once into TG tensor and computes C0 = A @ B0 and dC = A @ (B1 - B0), C1 = C0 + dC,
// eliminating catastrophic cancellation in C1 - C0 while running at full TF32 NAX throughput.
// Grid: (n / 64, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_sgemm_nn_pair_nax(
    const device float* a_mat [[buffer(0)]],
    const device float* b0_mat [[buffer(1)]],
    const device float* b1_mat [[buffer(2)]],
    device float* c0_mat [[buffer(3)]],
    device float* c1_mat [[buffer(4)]],
    constant TfExl3qLdlqArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.n) return;

  constexpr int BK = 32;
  threadgroup float a_tile[64 * BK];
  threadgroup float db_tile[BK * 64];
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tA(
      a_tile, dextents<int32_t, 2>(BK, 64));
  tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline> tDB(
      db_tile, dextents<int32_t, 2>(64, BK));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tB0(
      const_cast<device float*>(b0_mat), dextents<int32_t, 2>(int(a.n), int(a.k)));

  constexpr auto desc = matmul2d_descriptor(
      64, 64, BK, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sB0_0 = tB0.slice<64, BK>(int(c_base), 0);
  auto acc0 = op.template get_destination_cooperative_tensor<decltype(tA), decltype(sB0_0), float>();
  auto accd = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tDB), float>();
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) {
      acc0[i] = 0.0f;
      accd[i] = 0.0f;
    }
  }

  const uint ar0 = tid >> 3;
  const uint ac = (tid & 7u) << 2;
  const uint br0 = tid >> 4;
  const uint bc = (tid & 15u) << 2;

  for (uint kk = 0u; kk < a.k; kk += uint(BK)) {
    *(threadgroup float4*)(a_tile + ar0 * uint(BK) + ac) =
        *(const device float4*)(a_mat + ulong(r_base + ar0) * ulong(a.k) + ulong(kk + ac));
    *(threadgroup float4*)(a_tile + (ar0 + 32u) * uint(BK) + ac) =
        *(const device float4*)(a_mat + ulong(r_base + ar0 + 32u) * ulong(a.k) + ulong(kk + ac));
    #pragma unroll
    for (uint s = 0u; s < 2u; ++s) {
      const uint br = br0 + s * 16u;
      const ulong bidx = ulong(kk + br) * ulong(a.n) + ulong(c_base + bc);
      *(threadgroup float4*)(db_tile + br * 64u + bc) =
          *(const device float4*)(b1_mat + bidx) - *(const device float4*)(b0_mat + bidx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    auto sB0 = tB0.slice<64, BK>(int(c_base), int(kk));
    op.run(tA, sB0, acc0);
    op.run(tA, tDB, accd);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC0(
      c0_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  tensor<device float, dextents<int32_t, 2>, tensor_inline> tC1(
      c1_mat, dextents<int32_t, 2>(int(a.n), int(a.k)));
  auto sC0 = tC0.slice<64, 64>(int(c_base), int(r_base));
  auto sC1 = tC1.slice<64, 64>(int(c_base), int(r_base));
  acc0.store(sC0);
  #pragma clang loop unroll(full)
  for (ushort i = 0; i < acc0.get_capacity(); ++i) {
    if (acc0.is_valid_element(i)) accd[i] += acc0[i];
  }
  accd.store(sC1);
}

// Metal 4 NAX symmetric [K, K] Gram matrix G = W_hat @ W_hat^T (strict FP32, 0 B TG SRAM).
// Computes upper triangle (tg.x >= tg.y) and mirrors strictly-upper tiles into lower triangle.
// Grid: (k / 64, k / 64, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gram_wwt_nax(
    const device float* w_mat [[buffer(0)]],
    device float* g_mat [[buffer(1)]],
    constant TfExl3qLdlqArgs& a [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  using namespace mpp::tensor_ops;
  if (tg.x < tg.y) return;
  const uint c_base = tg.x * 64u;
  const uint r_base = tg.y * 64u;
  if (r_base >= a.k || c_base >= a.k) return;

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tW(
      const_cast<device float*>(w_mat), dextents<int32_t, 2>(int(a.n), int(a.k)));
  constexpr auto desc = matmul2d_descriptor(
      64, 64, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<8>> op;
  auto sA = tW.slice(0, int(r_base));
  auto sB = tW.slice(0, int(c_base));
  auto acc = op.template get_destination_cooperative_tensor<decltype(sA), decltype(sB), float>();
  op.run(sA, sB, acc);

  tensor<device float, dextents<int32_t, 2>, tensor_inline> tG(
      g_mat, dextents<int32_t, 2>(int(a.k), int(a.k)));
  auto sG = tG.slice<64, 64>(int(c_base), int(r_base));
  acc.store(sG);
  if (tg.x > tg.y) {
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (acc.is_valid_element(i)) {
        const auto idx = acc.get_multidimensional_index(i);
        g_mat[ulong(c_base + uint(idx[0])) * ulong(a.k) + ulong(r_base + uint(idx[1]))] = acc[i];
      }
    }
  }
}

#endif

// Single-pass GPU refit & metrics column statistics (6 floats per column, 48-bit compensated FP32).
// Output layout [6, n]:
//   out[0*n + c] = num    = sum_{r=0..k-1} w_orig * hw_hat  (data-free: w_wh)
//   out[1*n + c] = den    = sum_{r=0..k-1} w_hat  * hw_hat  (data-free: wh_sq)
//   out[2*n + c] = w_hw   = sum_{r=0..k-1} w_orig * hw      (data-free: sig_sq)
//   out[3*n + c] = sig_sq = sum_{r=0..k_orig-1} w_orig^2
//   out[4*n + c] = w_wh   = sum_{r=0..k_orig-1} w_orig * w_hat
//   out[5*n + c] = wh_sq  = sum_{r=0..k_orig-1} w_hat^2
// Grid: ((n + 31) / 32, 1, 1), TG = 256. Flag bit 0 (a.write_hat & 1): 1 = Hessian mode, 0 = data-free.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_refit_col_stats(
    const device float* w_orig [[buffer(0)]],
    const device float* w_hat [[buffer(1)]],
    const device float* hw_hat [[buffer(2)]],
    const device float* hw [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant TfExl3qRefitArgs& a [[buffer(5)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint col = tg * 32u + lane;
  const bool col_ok = col < a.n;
  const bool has_h = (a.write_hat & 1u) != 0u;
  const uint k_lim = (a.k_orig > 0u && a.k_orig <= a.k) ? a.k_orig : a.k;

  float hi[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  float lo[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  if (col_ok) {
    if (has_h) {
      const uint r0 = (sg * a.k) >> 3;
      const uint r1 = ((sg + 1u) * a.k) >> 3;
      const uint r_mid = min(r1, k_lim);
      for (uint r = r0; r < r_mid; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        const float hwh = hw_hat[idx];
        const float hwv = hw[idx];
        tf_exl3q_dd_add(hi[0], lo[0], wv * hwh);
        tf_exl3q_dd_add(hi[1], lo[1], hv * hwh);
        tf_exl3q_dd_add(hi[2], lo[2], wv * hwv);
        tf_exl3q_dd_add(hi[3], lo[3], wv * wv);
        tf_exl3q_dd_add(hi[4], lo[4], wv * hv);
        tf_exl3q_dd_add(hi[5], lo[5], hv * hv);
      }
      for (uint r = max(r0, k_lim); r < r1; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        const float hwh = hw_hat[idx];
        const float hwv = hw[idx];
        tf_exl3q_dd_add(hi[0], lo[0], wv * hwh);
        tf_exl3q_dd_add(hi[1], lo[1], hv * hwh);
        tf_exl3q_dd_add(hi[2], lo[2], wv * hwv);
      }
    } else {
      const uint r0 = (sg * k_lim) >> 3;
      const uint r1 = ((sg + 1u) * k_lim) >> 3;
      for (uint r = r0; r < r1; ++r) {
        const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
        const float wv = w_orig[idx];
        const float hv = w_hat[idx];
        tf_exl3q_dd_add(hi[3], lo[3], wv * wv);
        tf_exl3q_dd_add(hi[4], lo[4], wv * hv);
        tf_exl3q_dd_add(hi[5], lo[5], hv * hv);
      }
      hi[0] = hi[4]; lo[0] = lo[4];
      hi[1] = hi[5]; lo[1] = lo[5];
      hi[2] = hi[3]; lo[2] = lo[3];
    }
  }

  threadgroup float tg_hi[8][6][32];
  threadgroup float tg_lo[8][6][32];
  #pragma unroll
  for (uint m = 0u; m < 6u; ++m) {
    tg_hi[sg][m][lane] = hi[m];
    tg_lo[sg][m][lane] = lo[m];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (col_ok && sg < 6u) {
    float s_hi = 0.0f;
    float s_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(s_hi, s_lo, tg_hi[s][sg][lane], tg_lo[s][sg][lane]);
    }
    out[ulong(sg) * ulong(a.n) + ulong(col)] = s_hi + s_lo;
  }
}

// Scales columns in-place: w_hat[r, c] *= ratios[c] (and hw_hat[r, c] *= ratios[c] when write_hat & 1 != 0).
// Grid: ((n + 255) / 256, (k + 3) / 4, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_scale_cols_inplace(
    device float* w_hat [[buffer(0)]],
    device float* hw_hat [[buffer(1)]],
    const device float* ratios [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint col = tg.x * 256u + tid;
  const uint r0 = tg.y * 4u;
  if (col >= a.n || r0 >= a.k) return;
  const float sc = ratios[col];
  if (sc == 1.0f) return;
  const bool do_hw = (a.write_hat & 1u) != 0u;
  const uint r1 = min(r0 + 4u, a.k);
  for (uint r = r0; r < r1; ++r) {
    const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
    w_hat[idx] *= sc;
    if (do_hw) hw_hat[idx] *= sc;
  }
}

// Scales rows in-place: w_hat[r, c] *= row_ratios[r] with coalesced float4 accesses.
// Grid: ((n + 1023) / 1024, k, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_scale_rows_inplace(
    device float* w_hat [[buffer(0)]],
    const device float* row_ratios [[buffer(1)]],
    constant TfExl3qRefitArgs& a [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint r = tg.y;
  if (r >= a.k) return;
  const float sc = row_ratios[r];
  if (sc == 1.0f) return;
  const uint c4 = (tg.x * 256u + tid) * 4u;
  if (c4 >= a.n) return;
  device float* row = w_hat + ulong(r) * ulong(a.n);
  if (c4 + 4u <= a.n && ((a.n & 3u) == 0u)) {
    *(device float4*)(row + c4) *= sc;
  } else {
    const uint c_end = min(c4 + 4u, a.n);
    for (uint c = c4; c < c_end; ++c) row[c] *= sc;
  }
}

// Computes row dot products rhs[r] = sum_{c=0..n-1} hw[r, c] * w_hat[r, c] in 48-bit compensated FP32.
// Grid: (k, 1, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_suh_rhs_rows(
    const device float* hw [[buffer(0)]],
    const device float* w_hat [[buffer(1)]],
    device float* rhs [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint r = tg;
  if (r >= a.k) return;
  const device float* hw_r = hw + ulong(r) * ulong(a.n);
  const device float* wh_r = w_hat + ulong(r) * ulong(a.n);

  float hi = 0.0f;
  float lo = 0.0f;
  const uint n4 = a.n & ~3u;
  if ((a.n & 3u) == 0u) {
    for (uint c = tid * 4u; c < n4; c += 1024u) {
      const float4 p = (*(const device float4*)(hw_r + c)) * (*(const device float4*)(wh_r + c));
      tf_exl3q_dd_add(hi, lo, p.x);
      tf_exl3q_dd_add(hi, lo, p.y);
      tf_exl3q_dd_add(hi, lo, p.z);
      tf_exl3q_dd_add(hi, lo, p.w);
    }
  } else {
    for (uint c = tid; c < a.n; c += 256u) {
      tf_exl3q_dd_add(hi, lo, hw_r[c] * wh_r[c]);
    }
  }

  #pragma unroll
  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float o_hi = simd_shuffle_down(hi, off);
    const float o_lo = simd_shuffle_down(lo, off);
    tf_exl3q_dd_add_pair(hi, lo, o_hi, o_lo);
  }

  threadgroup float sg_hi[8];
  threadgroup float sg_lo[8];
  if (lane == 0u) {
    sg_hi[sg] = hi;
    sg_lo[sg] = lo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(t_hi, t_lo, sg_hi[s], sg_lo[s]);
    }
    rhs[r] = t_hi + t_lo;
  }
}

// Permutes or unpermutes 16-row strips of row-major [k, n].
// Flag bit 0 (a.write_hat & 1): 0 = gather dst[s] = src[perm[s]], 1 = scatter dst[perm[s]] = src[s].
// Grid: ((n + 31) / 32, k / 16, 1), TG = 256.
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_perm_rows(
    const device float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    const device uint* strip_perm [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint s = tg.y;
  const uint col = tg.x * 32u + lane;
  if (col >= a.n || s * 16u >= a.k) return;
  const uint p = strip_perm[s];
  if (p * 16u >= a.k) return;
  const bool invert = (a.write_hat & 1u) != 0u;
  const uint src_r0 = (invert ? s : p) * 16u;
  const uint dst_r0 = (invert ? p : s) * 16u;
  dst[ulong(dst_r0 + sg) * ulong(a.n) + ulong(col)] = src[ulong(src_r0 + sg) * ulong(a.n) + ulong(col)];
  dst[ulong(dst_r0 + sg + 8u) * ulong(a.n) + ulong(col)] = src[ulong(src_r0 + sg + 8u) * ulong(a.n) + ulong(col)];
}

// Scales w_rot[r, c] *= g_scales[c >> 7] in-place and optionally copies the scaled values into t_buf.
// Flag bit 0 (a.write_hat & 1): 1 = also write scaled output to t_buf.
// Grid: ((n + 255) / 256, (k + 3) / 4, 1), TG = 256.
// Fused per-128-col group scaling of w_rot, optional copy to t_buf, and exact 128x128 tile clip stats.
// Grid: (n / 128, k / 128, 1), TG = 128 (1 thread per column in the 128x128 Hadamard tile).
// write_hat bits: b0 = copy to t_buf, b1 = atomic-max [max_abs_bits, max_tile_rms_bits] into clip_stats[2 * g].
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_exl3q_scale_groups_copy(
    device float* w_rot [[buffer(0)]],
    device float* t_buf [[buffer(1)]],
    const device float* g_scales [[buffer(2)]],
    constant TfExl3qRefitArgs& a [[buffer(3)]],
    device atomic_uint* clip_stats [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint2 tg [[threadgroup_position_in_grid]]) {
  const uint g = tg.x;
  const uint col = g * 128u + tid;
  const uint r0 = tg.y * 128u;
  if (col >= a.n || r0 >= a.k) return;
  const float raw_g = g_scales[g];
  const float gv = isfinite(raw_g) ? raw_g : 1.0f;
  const bool do_scale = (gv != 1.0f);
  const bool do_copy = (a.write_hat & 1u) != 0u;
  const bool do_clip = (a.write_hat & 2u) != 0u;
  if (!do_scale && !do_copy && !do_clip) return;

  float max_a = 0.0f;
  float sum_sq = 0.0f;
  bool any_bad = false;
  const uint r1 = min(r0 + 128u, a.k);
  for (uint r = r0; r < r1; ++r) {
    const ulong idx = ulong(r) * ulong(a.n) + ulong(col);
    const float v = do_scale ? (w_rot[idx] * gv) : w_rot[idx];
    if (do_scale) w_rot[idx] = v;
    if (do_copy) t_buf[idx] = v;
    if (do_clip) {
      if (!isfinite(v)) {
        any_bad = true;
      } else {
        const float av = fabs(v);
        max_a = max(max_a, av);
        sum_sq = fma(av, av, sum_sq);
      }
    }
  }
  if (!do_clip) return;

  threadgroup float tg_max[4];
  threadgroup float tg_sq[4];
  threadgroup uint tg_bad[4];
  float sm = simd_max(max_a);
  float ss = simd_sum(sum_sq);
  uint sb = simd_or(any_bad ? 1u : 0u);
  if (lane == 0u) {
    tg_max[sg] = sm;
    tg_sq[sg] = ss;
    tg_bad[sg] = sb;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    const bool bad = (tg_bad[0] | tg_bad[1] | tg_bad[2] | tg_bad[3]) != 0u;
    const float tile_max = bad ? INFINITY : max(max(tg_max[0], tg_max[1]), max(tg_max[2], tg_max[3]));
    const float tot_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
    const float tile_rms = bad ? INFINITY : sqrt(tot_sq * (1.0f / 16384.0f));
    atomic_fetch_max_explicit(&clip_stats[2u * g], as_type<uint>(tile_max), memory_order_relaxed);
    atomic_fetch_max_explicit(&clip_stats[2u * g + 1u], as_type<uint>(tile_rms), memory_order_relaxed);
  }
}

// Computes weighted per-(candidate, group) MSE directly on GPU into out_mse[n_cands * n_groups].
// out_mse[ci * n_groups + gi] = sum_{j=0..m_per_g-1} tile_w[gi*m_per_g+j] * sum_{dr,dc} (orig - q * inv_g)^2.
// Grid: (n_cands * n_groups, 1, 1), TG = 256 (1 thread per 16x16 tile element).
[[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3q_gsearch_mse(
    const device float* orig [[buffer(0)]],
    const device float* q_out [[buffer(1)]],
    const device float* tile_w [[buffer(2)]],
    const device float* inv_g [[buffer(3)]],
    device float* out_mse [[buffer(4)]],
    constant TfExl3qGsearchMseArgs& a [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint tg [[threadgroup_position_in_grid]]) {
  const uint flat = tg;
  const uint total = a.n_cands * a.n_groups;
  if (flat >= total || a.n_groups == 0u) return;
  const uint ci = flat / a.n_groups;
  const uint gi = flat - ci * a.n_groups;
  const float ig = inv_g[flat];
  const ulong q_base = ulong(ci) * 16ul * ulong(a.n_samp);
  const uint dr = tid >> 4;
  const uint dc = tid & 15u;

  float hi = 0.0f;
  float lo = 0.0f;
  for (uint j = 0u; j < a.m_per_g; ++j) {
    const uint ti = gi * a.m_per_g + j;
    const float tw = tile_w[ti];
    const ulong off = ulong(dr) * ulong(a.n_samp) + ulong(ti * 16u + dc);
    const float diff = orig[off] - q_out[q_base + off] * ig;
    tf_exl3q_dd_add(hi, lo, tw * (diff * diff));
  }

  #pragma unroll
  for (ushort off = 16u; off > 0u; off >>= 1) {
    const float o_hi = simd_shuffle_down(hi, off);
    const float o_lo = simd_shuffle_down(lo, off);
    tf_exl3q_dd_add_pair(hi, lo, o_hi, o_lo);
  }

  threadgroup float sg_hi[8];
  threadgroup float sg_lo[8];
  if (lane == 0u) {
    sg_hi[sg] = hi;
    sg_lo[sg] = lo;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (sg == 0u && lane == 0u) {
    float t_hi = 0.0f;
    float t_lo = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
      tf_exl3q_dd_add_pair(t_hi, t_lo, sg_hi[s], sg_lo[s]);
    }
    out_mse[flat] = t_hi + t_lo;
  }
}
