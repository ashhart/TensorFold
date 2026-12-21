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

// Tiled 32x32 rank-16 LDLQ update: T[row_start..block_k] += U * (W_orig - W_hat); TG=256.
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

  // Threads 0..127 load U[32,16]; threads 128..255 load D = W_orig - W_hat [16,32] in parallel.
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

// Double-buffered 64x64 rank-128 LDLQ update: T[0..bk] += U[:, bk..bk+128] @ (W_orig - W_hat).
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

// Double-buffered fused dual 64x32 FP32 GEMM: C0 = A @ B0, C1 = A @ B1; grid (n/32, k/64, 1).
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

// Double-buffered fused dual 64x64 FP32 GEMM: C0 = A @ B0, C1 = A @ B1; grid (n/64, k/64, 1).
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
