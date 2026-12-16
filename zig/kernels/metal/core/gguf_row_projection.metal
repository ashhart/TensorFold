// GGUF affine row projections with full-precision FP32 metadata: 2- to 8-bit codes, group 16 or 32.
#include <metal_stdlib>
using namespace metal;

// Planted controls: TF_GRP_BAD_META 1 narrows scales/biases to bf16; TF_GRP_BAD_GROUP 1 misreads groups.
#ifndef TF_GRP_BAD_META
#define TF_GRP_BAD_META 0
#endif

#ifndef TF_GRP_BAD_GROUP
#define TF_GRP_BAD_GROUP 0
#endif

#include "row_projection_helpers.metal"

// RPS columns of MB rows at x.x[b], K split by 16 (512 a pass); FFMA sums in one order, scales are FP32.
template <int RPS, int MB, int BITS>
inline void tf_grp_rows(const device uint8_t* w, const device float* sc, const device float* bi,
                        const device bfloat* x0, int K, int GS, uint lane, thread float (*acc)[RPS]) {
  const size_t KB = size_t(K) * BITS / 8;
  const size_t KG = size_t(K / GS);
  const int FULL = (K / 512) * 512;
  const int per_lane = TF_GRP_BAD_GROUP ? max(GS / 16, 2) : (GS / 16);
  w += size_t(lane) * (16 * BITS / 8);
  sc += lane / per_lane;
  bi += lane / per_lane;
  const int xl = int(lane) * 16;
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = 0.0f;
  for (int k0 = 0;; k0 += 512) {
    if (k0 == FULL && !(FULL < K && int(lane) < (K - FULL) / 16)) break;
    float xt[MB][16];
    float sum[MB];
    for (int b = 0; b < MB; b++) sum[b] = tf_rp_load16<BITS, false>(x0 + size_t(b) * K + xl + k0, xt[b]);
    float col[MB];
    for (int j = 0; j < RPS; j++) {
      float s = sc[size_t(j) * KG];
      float b = bi[size_t(j) * KG];
      if (TF_GRP_BAD_META) { s = float(bfloat(s)); b = float(bfloat(b)); }
      for (int b2 = 0; b2 < MB; b2++) col[b2] = acc[b2][j];
      tf_rp_qdot16<MB, BITS>(w + size_t(j) * KB, xt, s, b, sum, col);
      for (int b2 = 0; b2 < MB; b2++) acc[b2][j] = col[b2];
    }
    w += size_t(512) * BITS / 8;
    sc += 512 / GS;
    bi += 512 / GS;
    if (k0 == FULL) break;
  }
  for (int j = 0; j < RPS; j++)
    for (int b = 0; b < MB; b++) acc[b][j] = simd_sum(acc[b][j]);
}

// dims: K, N, GS, rows, LD. X [rows, K] bf16; W [N, K*BITS/32] words; S, B [N, K/GS] float.
template <int RPS, int SG, int MB, int BITS, bool STRIDED = false>
[[max_total_threads_per_threadgroup(64)]]
[[kernel]] void tf_gguf_row_projection(const device bfloat* X [[buffer(0)]],
                                       const device uint32_t* W [[buffer(1)]],
                                       const device float* S [[buffer(2)]],
                                       const device float* B [[buffer(3)]],
                                       constant int* dims [[buffer(4)]],
                                       device bfloat* OUT [[buffer(5)]],
                                       uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]],
                                       uint thread_index_in_simdgroup [[thread_index_in_simdgroup]],
                                       uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]) {
  const int K = dims[0], N = dims[1], GS = dims[2], rows = dims[3];
  const int LD = STRIDED ? dims[4] : N;
  const uint lane = thread_index_in_simdgroup;
  const int row0 = (int(threadgroup_position_in_grid.x) * SG + int(simdgroup_index_in_threadgroup)) * RPS;
  if (row0 >= N) return;
  const size_t at = size_t(row0), KB = size_t(K) * BITS / 8, KG = size_t(K / GS);
  const device uint8_t* wr = (const device uint8_t*)W + at * KB;
  const device float* sr = S + at * KG;
  const device float* br = B + at * KG;
  int m = 0;
  #pragma clang loop unroll(disable)
  for (; m <= rows - MB; m += MB) {
    float acc[MB][RPS];
    tf_grp_rows<RPS, MB, BITS>(wr, sr, br, X + size_t(m) * K, K, GS, lane, acc);
    if (lane == 0)
      for (int b = 0; b < MB; b++)
        for (int j = 0; j < RPS; j++) OUT[size_t(m + b) * LD + row0 + j] = bfloat(acc[b][j]);
  }
  #pragma clang loop unroll(disable)
  for (; m < rows; m++) {
    float acc[1][RPS];
    tf_grp_rows<RPS, 1, BITS>(wr, sr, br, X + size_t(m) * K, K, GS, lane, acc);
    if (lane == 0)
      for (int j = 0; j < RPS; j++) OUT[size_t(m) * LD + row0 + j] = bfloat(acc[0][j]);
  }
}

template [[host_name("tf_gguf_row_projection_q2")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 2, false>) tf_gguf_row_projection<4, 2, 2, 2, false>;
template [[host_name("tf_gguf_row_projection_q3")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 3, false>) tf_gguf_row_projection<4, 2, 2, 3, false>;
template [[host_name("tf_gguf_row_projection_q4")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 4, false>) tf_gguf_row_projection<4, 2, 2, 4, false>;
template [[host_name("tf_gguf_row_projection_q5")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 5, false>) tf_gguf_row_projection<4, 2, 2, 5, false>;
template [[host_name("tf_gguf_row_projection_q6")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 6, false>) tf_gguf_row_projection<4, 2, 2, 6, false>;
template [[host_name("tf_gguf_row_projection_q8")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 8, false>) tf_gguf_row_projection<4, 2, 2, 8, false>;
template [[host_name("tf_gguf_row_projection_strided_q2")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 2, true>) tf_gguf_row_projection<4, 2, 2, 2, true>;
template [[host_name("tf_gguf_row_projection_strided_q3")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 3, true>) tf_gguf_row_projection<4, 2, 2, 3, true>;
template [[host_name("tf_gguf_row_projection_strided_q4")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 4, true>) tf_gguf_row_projection<4, 2, 2, 4, true>;
template [[host_name("tf_gguf_row_projection_strided_q5")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 5, true>) tf_gguf_row_projection<4, 2, 2, 5, true>;
template [[host_name("tf_gguf_row_projection_strided_q6")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 6, true>) tf_gguf_row_projection<4, 2, 2, 6, true>;
template [[host_name("tf_gguf_row_projection_strided_q8")]] [[kernel]] decltype(tf_gguf_row_projection<4, 2, 2, 8, true>) tf_gguf_row_projection<4, 2, 2, 8, true>;
