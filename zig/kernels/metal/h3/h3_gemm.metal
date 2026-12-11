// H3's products, 64 x 128 a threadgroup and 32 x 64 a warp; each output's K chain is MLX's, 32-deep steps in order.
namespace tfp {

template <bool BOUND>
inline void h3_step(thread frag<float> (&acc)[2][4], const device bfloat* A, const device bfloat* B, int lda, int ldb,
                    int kk, int kn, int rows, int cols, short2 home) {
  frag<bfloat> a[2][2], b[2][4];
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short k = 0; k < 2; k++) {
      if (BOUND) frag_get_in(a[m][k], A, lda, 16 * m, kk + 16 * k, home, rows, kk + kn);
      else frag_get(a[m][k], A, lda, 16 * m, kk + 16 * k, home);
    }
  }
  TF_UNROLL
  for (short k = 0; k < 2; k++) {
    TF_UNROLL
    for (short n = 0; n < 4; n++) {
      if (BOUND) frag_get_in(b[k][n], B, ldb, 16 * n, kk + 16 * k, home, cols, kk + kn);
      else frag_get(b[k][n], B, ldb, 16 * n, kk + 16 * k, home);
    }
  }
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short k = 0; k < 2; k++) {
      mma_16x32<false, true>(acc[m][0], acc[m][1], a[m][k], b[k][0], b[k][1]);
      mma_16x32<false, true>(acc[m][2], acc[m][3], a[m][k], b[k][2], b[k][3]);
    }
  }
}

// D [P[0], P[1]] = A [P[0], P[2]] * B^T [P[1], P[2]], N a multiple of 128; AM false bounds the rows.
template <bool AM>
inline void h3_gemm(const device bfloat* A, const device bfloat* B, device bfloat* D, const device int* P, uint3 tg,
                    uint sg, uint lane) {
  const int swz = P[8];
  const int ty = (int(tg.y) << swz) + (int(tg.x) & ((1 << swz) - 1)), tx = int(tg.x) >> swz;
  if (tx >= P[6] || ty >= P[7]) return;
  const int lda = P[3], ldb = P[4], ldd = P[5];
  const int row = ty * 64 + 32 * int(sg / 2), col = tx * 128 + 64 * int(sg % 2);
  A += long(P[13]) + long(P[10]) * tg.z + long(row) * lda;
  B += long(P[14]) + long(P[11]) * tg.z + long(col) * ldb;
  D += long(P[12]) * tg.z + long(row) * ldd + col;
  const int rows = AM ? 32 : min(32, P[0] - row), cols = 64;
  const bool full = AM || rows == 32;
  const bool live = rows > 0;
  const short2 home = frag_home(ushort(lane));
  frag<float> acc[2][4];
  TF_UNROLL
  for (short m = 0; m < 2; m++) TF_UNROLL for (short n = 0; n < 4; n++) acc[m][n] = frag<float>(0);
  const int kblocks = P[9];
#pragma clang loop unroll(disable)
  for (int kb = 0; kb < kblocks; kb++) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < 256; kk += 32) h3_step<false>(acc, A, B, lda, ldb, kk, 32, rows, cols, home);
    } else if (live) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < 256; kk += 32) h3_step<true>(acc, A, B, lda, ldb, kk, 32, rows, cols, home);
    }
    A += 256;
    B += 256;
  }
  const int rest = P[2] - kblocks * 256;
  if (rest > 0) {
    simdgroup_barrier(mem_flags::mem_none);
    if (live) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < rest; kk += 32) h3_step<true>(acc, A, B, lda, ldb, kk, max(0, rest - kk), rows, cols, home);
    }
  }
  if (!live) return;
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short n = 0; n < 4; n++) {
      if (full) frag_put(acc[m][n], D, ldd, 16 * m, 16 * n, home);
      else frag_put_in(acc[m][n], D, ldd, 16 * m, 16 * n, home, rows, cols);
    }
  }
}

}  // namespace tfp

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void h3_gemm_32x64(
  const device bfloat16_t* A [[buffer(0)]],
  const device bfloat16_t* B [[buffer(1)]],
  const device int32_t* P [[buffer(2)]],
  device bfloat16_t* D [[buffer(3)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  tfp::h3_gemm<true>(A, B, D, P, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
}

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void h3_gemm_32x64_ragged(
  const device bfloat16_t* A [[buffer(0)]],
  const device bfloat16_t* B [[buffer(1)]],
  const device int32_t* P [[buffer(2)]],
  device bfloat16_t* D [[buffer(3)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  tfp::h3_gemm<false>(A, B, D, P, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
}

namespace tfp {

inline bfloat h3_swiglu_bf(float g_f, float v_f) {
  const float g = float(bfloat(g_f));
  const float v = float(bfloat(v_f));
  const float silu = float(bfloat(g * float(bfloat(1.0f / (1.0f + exp(-g))))));
  return bfloat(silu * v);
}

inline void h3_put_swiglu(thread const frag<float>& fg, thread const frag<float>& fv, device bfloat* p, int ld, int r,
                          int c, short2 home) {
  device bfloat* q = p + (r + home.y) * ld + (c + home.x);
  TF_UNROLL
  for (short e = 0; e < 8; e++) q[(e >> 2) * 8 * ld + (e & 3)] = h3_swiglu_bf(fg[e], fv[e]);
}

inline void h3_put_swiglu_in(thread const frag<float>& fg, thread const frag<float>& fv, device bfloat* p, int ld,
                             int r, int c, short2 home, int nr, int nc) {
  TF_UNROLL
  for (short e = 0; e < 8; e++) {
    const int rr = r + home.y + (e >> 2) * 8, cc = c + home.x + (e & 3);
    if (rr < nr && cc < nc) p[rr * ld + cc] = h3_swiglu_bf(fg[e], fv[e]);
  }
}

template <bool BOUND>
inline void h3_step_swiglu(thread frag<float> (&acc_g)[2][2], thread frag<float> (&acc_v)[2][2], const device bfloat* A,
                           const device bfloat* Bg, const device bfloat* Bv, int lda, int ldb, int kk, int kn,
                           int rows, int cols, short2 home) {
  frag<bfloat> a[2][2], bg[2][2], bv[2][2];
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short k = 0; k < 2; k++) {
      if (BOUND) frag_get_in(a[m][k], A, lda, 16 * m, kk + 16 * k, home, rows, kk + kn);
      else frag_get(a[m][k], A, lda, 16 * m, kk + 16 * k, home);
    }
  }
  TF_UNROLL
  for (short k = 0; k < 2; k++) {
    TF_UNROLL
    for (short n = 0; n < 2; n++) {
      if (BOUND) {
        frag_get_in(bg[k][n], Bg, ldb, 16 * n, kk + 16 * k, home, cols, kk + kn);
        frag_get_in(bv[k][n], Bv, ldb, 16 * n, kk + 16 * k, home, cols, kk + kn);
      } else {
        frag_get(bg[k][n], Bg, ldb, 16 * n, kk + 16 * k, home);
        frag_get(bv[k][n], Bv, ldb, 16 * n, kk + 16 * k, home);
      }
    }
  }
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short k = 0; k < 2; k++) {
      mma_16x32<false, true>(acc_g[m][0], acc_g[m][1], a[m][k], bg[k][0], bg[k][1]);
      mma_16x32<false, true>(acc_v[m][0], acc_v[m][1], a[m][k], bv[k][0], bv[k][1]);
    }
  }
}

// Fused D [P[0], P[1]] = SwiGLU(A * B^T) for B [2*P[1], P[2]], P[1] % 64 == 0, P[10] = gate_first.
template <bool AM>
inline void h3_gemm_swiglu(const device bfloat* A, const device bfloat* B, device bfloat* D, const device int* P,
                           uint3 tg, uint sg, uint lane) {
  const int swz = P[8];
  const int ty = (int(tg.y) << swz) + (int(tg.x) & ((1 << swz) - 1)), tx = int(tg.x) >> swz;
  if (tx >= P[6] || ty >= P[7]) return;
  const int lda = P[3], ldb = P[4], ldd = P[5], mlp = P[1];
  const int row = ty * 64 + 32 * int(sg / 2), col = tx * 64 + 32 * int(sg % 2);
  const int gate_off = P[10] ? 0 : mlp, val_off = P[10] ? mlp : 0;
  A += long(row) * lda;
  const device bfloat* Bg = B + long(gate_off + col) * ldb;
  const device bfloat* Bv = B + long(val_off + col) * ldb;
  D += long(row) * ldd + col;
  const int rows = AM ? 32 : min(32, P[0] - row), cols = 32;
  const bool full = AM || rows == 32;
  const bool live = rows > 0;
  const short2 home = frag_home(ushort(lane));
  frag<float> acc_g[2][2], acc_v[2][2];
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short n = 0; n < 2; n++) {
      acc_g[m][n] = frag<float>(0);
      acc_v[m][n] = frag<float>(0);
    }
  }
  const int kblocks = P[9];
#pragma clang loop unroll(disable)
  for (int kb = 0; kb < kblocks; kb++) {
    threadgroup_barrier(mem_flags::mem_none);
    if (full) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < 256; kk += 32) h3_step_swiglu<false>(acc_g, acc_v, A, Bg, Bv, lda, ldb, kk, 32, rows, cols, home);
    } else if (live) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < 256; kk += 32) h3_step_swiglu<true>(acc_g, acc_v, A, Bg, Bv, lda, ldb, kk, 32, rows, cols, home);
    }
    A += 256;
    Bg += 256;
    Bv += 256;
  }
  const int rest = P[2] - kblocks * 256;
  if (rest > 0) {
    simdgroup_barrier(mem_flags::mem_none);
    if (live) {
#pragma clang loop unroll(disable)
      for (int kk = 0; kk < rest; kk += 32) h3_step_swiglu<true>(acc_g, acc_v, A, Bg, Bv, lda, ldb, kk, max(0, rest - kk), rows, cols, home);
    }
  }
  if (!live) return;
  TF_UNROLL
  for (short m = 0; m < 2; m++) {
    TF_UNROLL
    for (short n = 0; n < 2; n++) {
      if (full) h3_put_swiglu(acc_g[m][n], acc_v[m][n], D, ldd, 16 * m, 16 * n, home);
      else h3_put_swiglu_in(acc_g[m][n], acc_v[m][n], D, ldd, 16 * m, 16 * n, home, rows, cols);
    }
  }
}

}  // namespace tfp

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void h3_gemm_32x32_swiglu(
  const device bfloat16_t* A [[buffer(0)]],
  const device bfloat16_t* B [[buffer(1)]],
  const device int32_t* P [[buffer(2)]],
  device bfloat16_t* D [[buffer(3)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  tfp::h3_gemm_swiglu<true>(A, B, D, P, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
}

[[max_total_threads_per_threadgroup(128)]]
[[kernel]] void h3_gemm_32x32_swiglu_ragged(
  const device bfloat16_t* A [[buffer(0)]],
  const device bfloat16_t* B [[buffer(1)]],
  const device int32_t* P [[buffer(2)]],
  device bfloat16_t* D [[buffer(3)]],
  uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
  uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
  uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  tfp::h3_gemm_swiglu<false>(A, B, D, P, threadgroup_position_in_grid, simdgroup_index_in_threadgroup, thread_index_in_simdgroup);
}
