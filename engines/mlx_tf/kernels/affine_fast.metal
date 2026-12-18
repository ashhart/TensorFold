// Coalesced 6-bit and 8-bit MLX affine GEMV and fused LM-head argmax; bit-identical to qmv_affine_any.

// Two rows over qmv_affine_any's lane partition and order: lane l takes element c * 32 + l of every 32-element chunk.
inline float2 af_rows2_exact(const device bfloat* X, const device uint* w0, const device uint* w1,
                             const device uchar* scales, const device uchar* biases, size_t sb0, size_t sb1,
                             bool has_r1, uint bits, constant AffineParams& p, ushort lane) {
  const uint mask = (1u << bits) - 1u;
  const uint chunks_per_g = p.gs >> 5;
  const uint groups = p.K / p.gs;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint g = 0u; g < groups; ++g) {
    const float sc0 = load_sb(scales, sb0 + g, p.sb_dtype);
    const float bi0 = load_sb(biases, sb0 + g, p.sb_dtype);
    const float sc1 = has_r1 ? load_sb(scales, sb1 + g, p.sb_dtype) : 0.0f;
    const float bi1 = has_r1 ? load_sb(biases, sb1 + g, p.sb_dtype) : 0.0f;
    const uint c_base = g * chunks_per_g;
    for (uint ci = 0u; ci < chunks_per_g; ++ci) {
      const uint c = c_base + ci;
      const float xv = float(X[c * 32u + uint(lane)]);
      const uint q0 = extract_q_lane(w0 + (size_t)c * bits, lane, bits, mask);
      acc0 = fma(fma(float(q0), sc0, bi0), xv, acc0);
      if (has_r1) {
        const uint q1 = extract_q_lane(w1 + (size_t)c * bits, lane, bits, mask);
        acc1 = fma(fma(float(q1), sc1, bi1), xv, acc1);
      }
    }
  }
  return float2(simd_sum(acc0), has_r1 ? simd_sum(acc1) : 0.0f);
}

// Single-token affine GEMV for 6 or 8 bits (gs 32/64/128, K % 64 == 0): 2 rows/SG, 8 rows/TG, shared X loads.
inline void af_qmv_1(const device bfloat* X, const device uint* W, const device uchar* scales,
                     const device uchar* biases, device bfloat* Y, constant AffineParams& p, uint bits, uint grp,
                     ushort sg, ushort lane) {
  const uint r0 = grp * 8u + uint(sg) * 2u;
  if (r0 >= p.N) return;
  const bool has_r1 = (r0 + 1u) < p.N;
  const uint words_per_row = (p.K >> 5) * bits;
  const uint groups = p.K / p.gs;
  const device uint* wr0 = W + (size_t)r0 * words_per_row;
  const device uint* wr1 = has_r1 ? (wr0 + words_per_row) : wr0;
  const size_t sb0 = (size_t)r0 * groups;
  const size_t sb1 = has_r1 ? (sb0 + groups) : sb0;
  const float2 acc = af_rows2_exact(X, wr0, wr1, scales, biases, sb0, sb1, has_r1, bits, p, lane);
  if (lane == 0u) {
    Y[r0] = (p.add_res != 0u) ? bfloat(float(Y[r0]) + acc[0]) : bfloat(acc[0]);
    if (has_r1) Y[r0 + 1u] = (p.add_res != 0u) ? bfloat(float(Y[r0 + 1u]) + acc[1]) : bfloat(acc[1]);
  }
}

// Fused LM-head GEMV + stage-1 argmax (32 vocab rows/TG, 128 threads): argmax_stage1's values, order and ties.
inline void af_qmv_1_argmax(const device bfloat* X, const device uint* W, const device uchar* scales,
                            const device uchar* biases, device float* chunk_val, device uint* chunk_idx,
                            constant AffineParams& p, uint bits, uint tile, ushort sg, ushort lane,
                            threadgroup float* sg_v, threadgroup uint* sg_i) {
  const uint base_row = tile * 32u + uint(sg) * 8u;
  const uint words_per_row = (p.K >> 5) * bits;
  const uint groups = p.K / p.gs;
  float best_v = -INFINITY;
  uint best_i = 0xFFFFFFFFu;
  for (uint pair = 0u; pair < 4u; ++pair) {
    const uint r0 = base_row + pair * 2u;
    if (r0 >= p.N) break;
    const bool has_r1 = (r0 + 1u) < p.N;
    const device uint* wr0 = W + (size_t)r0 * words_per_row;
    const device uint* wr1 = has_r1 ? (wr0 + words_per_row) : wr0;
    const size_t sb0 = (size_t)r0 * groups;
    const size_t sb1 = has_r1 ? (sb0 + groups) : sb0;
    const float2 acc = af_rows2_exact(X, wr0, wr1, scales, biases, sb0, sb1, has_r1, bits, p, lane);
    if (lane == 0u) {
      const float v0 = float(bfloat(acc[0]));
      if (isfinite(v0) && (v0 > best_v || (v0 == best_v && r0 < best_i))) { best_v = v0; best_i = r0; }
      if (has_r1) {
        const float v1 = float(bfloat(acc[1]));
        if (isfinite(v1) && (v1 > best_v || (v1 == best_v && (r0 + 1u) < best_i))) { best_v = v1; best_i = r0 + 1u; }
      }
    }
  }
  if (lane == 0u) { sg_v[sg] = best_v; sg_i[sg] = best_i; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0u && lane == 0u) {
    float bv = sg_v[0];
    uint bi = sg_i[0];
    UNROLL for (uint s = 1u; s < 4u; ++s) {
      if (sg_v[s] > bv || (sg_v[s] == bv && sg_i[s] < bi)) { bv = sg_v[s]; bi = sg_i[s]; }
    }
    chunk_val[tile] = bv;
    chunk_idx[tile] = bi;
  }
}

kernel void qmv_1_u6(const device bfloat* X [[buffer(0)]],
                     const device uint* W [[buffer(1)]],
                     const device uchar* scales [[buffer(2)]],
                     const device uchar* biases [[buffer(3)]],
                     device bfloat* Y [[buffer(4)]],
                     constant AffineParams& p [[buffer(5)]],
                     uint grp [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  af_qmv_1(X, W, scales, biases, Y, p, 6u, grp, sg, lane);
}

kernel void qmv_1_u6_argmax(const device bfloat* X [[buffer(0)]],
                            const device uint* W [[buffer(1)]],
                            const device uchar* scales [[buffer(2)]],
                            const device uchar* biases [[buffer(3)]],
                            device float* chunk_val [[buffer(4)]],
                            device uint* chunk_idx [[buffer(5)]],
                            constant AffineParams& p [[buffer(6)]],
                            uint tile [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_v[4];
  threadgroup uint sg_i[4];
  af_qmv_1_argmax(X, W, scales, biases, chunk_val, chunk_idx, p, 6u, tile, sg, lane, sg_v, sg_i);
}

kernel void qmv_1_u8(const device bfloat* X [[buffer(0)]],
                     const device uint* W [[buffer(1)]],
                     const device uchar* scales [[buffer(2)]],
                     const device uchar* biases [[buffer(3)]],
                     device bfloat* Y [[buffer(4)]],
                     constant AffineParams& p [[buffer(5)]],
                     uint grp [[threadgroup_position_in_grid]],
                     ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]]) {
  af_qmv_1(X, W, scales, biases, Y, p, 8u, grp, sg, lane);
}

kernel void qmv_1_u8_argmax(const device bfloat* X [[buffer(0)]],
                            const device uint* W [[buffer(1)]],
                            const device uchar* scales [[buffer(2)]],
                            const device uchar* biases [[buffer(3)]],
                            device float* chunk_val [[buffer(4)]],
                            device uint* chunk_idx [[buffer(5)]],
                            constant AffineParams& p [[buffer(6)]],
                            uint tile [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]]) {
  threadgroup float sg_v[4];
  threadgroup uint sg_i[4];
  af_qmv_1_argmax(X, W, scales, biases, chunk_val, chunk_idx, p, 8u, tile, sg, lane, sg_v, sg_i);
}
