// EXLR8 dense matrices stored by row: int4 g32, MXFP8, FP8 block, FP8 row, bf16, fp32, decoded to the reference's fp32.
#include <metal_stdlib>
using namespace metal;

// Formats as the record numbers them; 12 is int4 g32 in the input-sharded layout (q4 [in/128, out, 64]).
constant constexpr uint TF_INT4 = 2, TF_MXFP8 = 3, TF_FP8_BLOCK = 4, TF_FP8_ROW = 5, TF_BF16 = 6, TF_FP32 = 7, TF_INT4_IN = 12;

// Rows [out0, out0 + outs) of one matrix over its inputs [in0, in0 + ins); w and s are byte offsets into W.
struct TfDenseJob {
  uint format, out0, outs, in0;
  uint ins, out_total, in_total, x_col;
  uint y_col, pad0, pad1, pad2;
  ulong w, s;
};
struct TfDenseRows {
  uint rows, x_stride, y_stride, y_f32;
};

// An E4M3 code's value: its 7 low bits as fp16 bits are the value times 2^-8 (normal and subnormal alike).
inline float tf_e4m3(uint code) {
  return tf_e8_value(code);
}
#if defined(TF_EXLR8_FAST_DENSE) || defined(TF_GLM_M3_FAST)
// Four E4M3 codes as fp16 bits of their values times 2^-8; codes 0x7f and 0xff become signed quiet NaN, as in tf_e4m3.
inline half4 tf_e4m3x4_scaled(uint q) {
  const uint lo = q & 0x007F007Fu, hi = (q >> 8) & 0x007F007Fu;
  const uint a = ((lo << 7) | ((q & 0x00800080u) << 8)) ^ (((lo + 0x00010001u) & 0x00800080u) * 0x83u);
  const uint b = ((hi << 7) | (((q >> 8) & 0x00800080u) << 8)) ^ (((hi + 0x00010001u) & 0x00800080u) * 0x83u);
  const half2 ha = as_type<half2>(a), hb = as_type<half2>(b);
  return half4(ha.x, hb.x, ha.y, hb.y);
}
// Four E4M3 codes' values, tf_e4m3 of each byte, decoded before any scale multiplies them.
inline float4 tf_fp8x4(uint q) {
  return float4(tf_e4m3x4_scaled(q)) * 256.0f;
}
#endif

// Lane `lane`'s four weights of matrix row o at chunk inputs 4 lane .. 4 lane + 3, chunk c (128 inputs from in0).
inline void tf_dense_weights(const device uchar* W, TfDenseJob j, uint o, uint c, uint lane, thread float (&w)[4]) {
  const uint i = j.in0 + 128 * c + 4 * lane;
  if ((j.format & 131072u) || (j.format & 4096u) || j.format == 8u || j.format == 264u || j.format == 13u || j.format == 9u) {
    for (uint n = 0; n < 4; ++n)
      w[n] = tf_e8_dense_v4(W, j.format, o, i + n, j.out_total, j.in_total, j.w, j.s, j.pad0);
    return;
  }
  switch (j.format) {
    case TF_INT4: {
      const ushort q = *reinterpret_cast<const device ushort*>(W + j.w + ulong(o) * (j.in_total / 2) + i / 2);
      const float s = float(*reinterpret_cast<const device half*>(W + j.s + 2 * (ulong(o) * (j.in_total / 32) + i / 32)));
      for (uint n = 0; n < 4; ++n) w[n] = float(int((q >> (4 * n)) & 15u) - 8) * s;
      break;
    }
    case TF_INT4_IN: {
      const ulong g = ulong(i / 128) * j.out_total + o;
      const ushort q = *reinterpret_cast<const device ushort*>(W + j.w + g * 64 + (i % 128) / 2);
      const float s = float(*reinterpret_cast<const device half*>(W + j.s + 2 * (g * 4 + (i % 128) / 32)));
      for (uint n = 0; n < 4; ++n) w[n] = float(int((q >> (4 * n)) & 15u) - 8) * s;
      break;
    }
    case TF_MXFP8: {
      const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + i);
      const uint e = W[j.s + ulong(o) * (j.in_total / 32) + i / 32];
      // 2^(e - 127), including the FP32 subnormal at exponent zero.
      const float s = tf_e8_power(e);
      for (uint n = 0; n < 4; ++n) w[n] = tf_e4m3((q >> (8 * n)) & 0xFFu) * s;
      break;
    }
    case TF_FP8_BLOCK:
    case TF_FP8_ROW: {
      const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + i);
      const ulong at = j.format == TF_FP8_ROW ? ulong(o) : ulong(o / 128) * ((j.in_total + 127) / 128) + i / 128;
      const float s = reinterpret_cast<const device float*>(W + j.s)[at];
      // one rounding, as the reference's E4M3 times its fp32 scale
      for (uint n = 0; n < 4; ++n) w[n] = tf_e4m3((q >> (8 * n)) & 0xFFu) * s;
      break;
    }
    case TF_BF16: {
      const uint2 q = *reinterpret_cast<const device uint2*>(W + j.w + 2 * (ulong(o) * j.in_total + i));
      w[0] = as_type<float>(q.x << 16);
      w[1] = as_type<float>(q.x & 0xFFFF0000u);
      w[2] = as_type<float>(q.y << 16);
      w[3] = as_type<float>(q.y & 0xFFFF0000u);
      break;
    }
    default: {
      const float4 q = *reinterpret_cast<const device float4*>(W + j.w + 4 * (ulong(o) * j.in_total + i));
      w[0] = q.x, w[1] = q.y, w[2] = q.z, w[3] = q.w;
      break;
    }
  }
}

// A final partial chunk: the lane's first nv inputs, the rest zero (only element-wise formats end in one).
inline void tf_dense_tail(const device uchar* W, TfDenseJob j, uint o, uint c, uint lane, uint nv, thread float (&w)[4]) {
  const uint i = j.in0 + 128 * c + 4 * lane;
  for (uint n = 0; n < 4; ++n) w[n] = n < nv ? tf_e8_dense_v4(W, j.format, o, i + n, j.out_total, j.in_total, j.w, j.s, j.pad0) : 0.0f;
}

// The inputs of chunk c in a job (128 but in a final partial chunk) and how many of them are the lane's (0-4).
inline uint tf_dense_left(TfDenseJob j, uint c) {
  return min(j.ins - 128 * c, 128u);
}
inline uint tf_dense_valid(uint left, uint lane) {
  return 4 * lane < left ? min(left - 4 * lane, 4u) : 0u;
}

// The lane's partial sums, added over the simdgroup in one fixed butterfly (the CUDA kernels pair lanes the same way).
inline float tf_dense_lanes(float v) {
  for (ushort d = 16; d > 0; d >>= 1) v += simd_shuffle_xor(v, d);
  return v;
}
#ifdef TF_EXLR8_FAST_DENSE
inline uint tf_bf16x2(float a, float b) {
  return uint(as_type<ushort>(bfloat(a))) | (uint(as_type<ushort>(bfloat(b))) << 16);
}
inline float4 tf_bf16x4(uint a, uint b) {
  return float4(as_type<float>(a << 16), as_type<float>(a & 0xFFFF0000u),
                as_type<float>(b << 16), as_type<float>(b & 0xFFFF0000u));
}
#endif

// A threadgroup is 8 Q rows of one job (Q a simdgroup, the same sums whatever Q); inputs 128 at a time via xs.
template <uint R, uint Q>
inline void tf_dense_job(const device float* X, const device uchar* W, TfDenseJob j, uint block, constant TfDenseRows& a,
                         device uchar* Y, uint sg, uint lane, uint tid, threadgroup float* xs) {
  const uint rows = min(a.rows, R), o0 = 8 * Q * block + Q * sg;
#ifdef TF_EXLR8_FAST_DENSE
  if ((j.in0 & 127u) == 0u && (j.in_total & 15u) == 0u && (j.w & 15ul) == 0ul && (j.x_col % 4u) == 0u &&
      (a.x_stride % 4u) == 0u && (j.ins % 512u) == 0u &&
      (j.format == TF_FP8_BLOCK || j.format == TF_BF16 || j.format == TF_FP32)) {
    const device float4* X4 = reinterpret_cast<const device float4*>(X + j.x_col);
    const ulong x_s4 = ulong(a.x_stride >> 2);
    constexpr uint CQ = (R > 8u && Q > 2u) ? 2u : Q;
    for (uint q0 = 0u; q0 < Q; q0 += CQ) {
      float acc[CQ][R];
      for (uint q = 0; q < CQ; ++q) for (uint r = 0; r < R; ++r) acc[q][r] = 0.0f;
      if (j.format == TF_FP8_BLOCK) {
        const uint c512 = j.ins / 512u, sb_cols = (j.in_total + 127u) / 128u, sb0 = (j.in0 >> 7) + (lane >> 3);
        const device float* S = reinterpret_cast<const device float*>(W + j.s);
        if (R == 1u) {
          for (uint c = 0; c < c512; ++c) {
            const uint x_off = c * 128u + lane * 4u, sb = sb0 + c * 4u;
            const float4 x0 = X4[x_off], x1 = X4[x_off + 1u], x2 = X4[x_off + 2u], x3 = X4[x_off + 3u];
            for (uint q = 0; q < CQ; ++q) {
              if (o0 + q0 + q >= j.outs) break;
              const uint o = j.out0 + o0 + q0 + q;
              const uint4 qw = *reinterpret_cast<const device uint4*>(W + j.w + ulong(o) * j.in_total + j.in0 + c * 512u + lane * 16u);
              const float s = S[ulong(o / 128u) * sb_cols + sb];
              acc[q][0] = fma(dot(tf_fp8x4(qw.x), x0) + dot(tf_fp8x4(qw.y), x1) +
                              dot(tf_fp8x4(qw.z), x2) + dot(tf_fp8x4(qw.w), x3), s, acc[q][0]);
            }
          }
        } else if (R <= 8u) {
          threadgroup float4* xf4 = reinterpret_cast<threadgroup float4*>(xs);
          for (uint c = 0; c < c512; ++c) {
            for (uint idx = tid; idx < rows * 128u; idx += 256u) {
              const uint rr = idx >> 7, col4 = idx & 127u;
              xf4[idx] = X4[ulong(rr) * x_s4 + c * 128u + col4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint sb = sb0 + c * 4u;
            for (uint q = 0; q < CQ; ++q) {
              if (o0 + q0 + q >= j.outs) break;
              const uint o = j.out0 + o0 + q0 + q;
              const uint4 qw = *reinterpret_cast<const device uint4*>(W + j.w + ulong(o) * j.in_total + j.in0 + c * 512u + lane * 16u);
              const float s = S[ulong(o / 128u) * sb_cols + sb];
              const float4 w0 = tf_fp8x4(qw.x), w1 = tf_fp8x4(qw.y), w2 = tf_fp8x4(qw.z), w3 = tf_fp8x4(qw.w);
              for (uint r = 0; r < R; ++r) {
                if (r >= rows) break;
                const uint xb = r * 128u + lane * 4u;
                acc[q][r] = fma(dot(w0, xf4[xb]) + dot(w1, xf4[xb + 1u]) +
                                dot(w2, xf4[xb + 2u]) + dot(w3, xf4[xb + 3u]), s, acc[q][r]);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        } else {
          for (uint c = 0; c < c512; ++c) {
            const uint sb = sb0 + c * 4u;
            for (uint q = 0; q < CQ; ++q) {
              if (o0 + q0 + q >= j.outs) break;
              const uint o = j.out0 + o0 + q0 + q;
              const uint4 qw = *reinterpret_cast<const device uint4*>(W + j.w + ulong(o) * j.in_total + j.in0 + c * 512u + lane * 16u);
              const float s = S[ulong(o / 128u) * sb_cols + sb];
              const float4 w0 = tf_fp8x4(qw.x), w1 = tf_fp8x4(qw.y), w2 = tf_fp8x4(qw.z), w3 = tf_fp8x4(qw.w);
              for (uint r = 0; r < R; ++r) {
                if (r >= rows) break;
                const ulong xb = ulong(r) * x_s4 + c * 128u + lane * 4u;
                acc[q][r] = fma(dot(w0, X4[xb]) + dot(w1, X4[xb + 1u]) +
                                dot(w2, X4[xb + 2u]) + dot(w3, X4[xb + 3u]), s, acc[q][r]);
              }
            }
          }
        }
      } else if (j.format == TF_BF16) {
        const uint c256 = j.ins / 256u;
        if (R == 1u) {
          for (uint c = 0; c < c256; ++c) {
            const uint x_off = c * 64u + lane * 2u;
            const float4 x0 = X4[x_off], x1 = X4[x_off + 1u];
            for (uint q = 0; q < CQ; ++q) {
              if (o0 + q0 + q >= j.outs) break;
              const uint o = j.out0 + o0 + q0 + q;
              const uint4 qw = *reinterpret_cast<const device uint4*>(W + j.w + 2ul * (ulong(o) * j.in_total + j.in0 + c * 256u + lane * 8u));
              acc[q][0] += dot(tf_bf16x4(qw.x, qw.y), x0) + dot(tf_bf16x4(qw.z, qw.w), x1);
            }
          }
        } else {
          threadgroup float4* xf4 = reinterpret_cast<threadgroup float4*>(xs);
          for (uint c = 0; c < c256; ++c) {
            for (uint idx = tid; idx < rows * 64u; idx += 256u) {
              const uint rr = idx >> 6, col4 = idx & 63u;
              xf4[idx] = X4[ulong(rr) * x_s4 + c * 64u + col4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = 0; q < CQ; ++q) {
              if (o0 + q0 + q >= j.outs) break;
              const uint o = j.out0 + o0 + q0 + q;
              const uint4 qw = *reinterpret_cast<const device uint4*>(W + j.w + 2ul * (ulong(o) * j.in_total + j.in0 + c * 256u + lane * 8u));
              const float4 w0 = tf_bf16x4(qw.x, qw.y), w1 = tf_bf16x4(qw.z, qw.w);
              for (uint r = 0; r < R; ++r) {
                if (r >= rows) break;
                const uint xb = r * 64u + lane * 2u;
                acc[q][r] += dot(w0, xf4[xb]) + dot(w1, xf4[xb + 1u]);
              }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
          }
        }
      } else {
        const uint c128 = j.ins / 128u;
        const ulong in_s4 = ulong(j.in_total >> 2), in0_4 = ulong(j.in0 >> 2);
        const device float4* W4 = reinterpret_cast<const device float4*>(W + j.w);
        for (uint c = 0; c < c128; ++c) {
          const uint x_off = c * 32u + lane;
          for (uint q = 0; q < CQ; ++q) {
            if (o0 + q0 + q >= j.outs) break;
            const float4 wv = W4[ulong(j.out0 + o0 + q0 + q) * in_s4 + in0_4 + x_off];
            for (uint r = 0; r < R; ++r) if (r < rows) acc[q][r] += dot(wv, X4[ulong(r) * x_s4 + x_off]);
          }
        }
      }
      for (uint q = 0; q < CQ; ++q) {
        if (o0 + q0 + q >= j.outs) break;
        for (uint r = 0; r < R; ++r) {
          const float v = tf_dense_lanes(acc[q][r]);
          if (lane != 0 || r >= rows) continue;
          const ulong at = ulong(r) * a.y_stride + j.y_col + o0 + q0 + q;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[at] = v;
          else reinterpret_cast<device bfloat*>(Y)[at] = bfloat(v);
        }
      }
    }
    return;
  }
#endif
  float acc[Q][R];
  for (uint q = 0; q < Q; ++q)
    for (uint r = 0; r < R; ++r) acc[q][r] = 0.0f;
  for (uint c = 0; c < (j.ins + 127) / 128; ++c) {
    // inputs past ins are never read; their terms are left out, not added as zero
    const uint left = tf_dense_left(j, c), nv = tf_dense_valid(left, lane);
    for (uint i = tid; i < R * 128; i += 256)
      xs[i] = i / 128 < rows && i % 128 < left ? X[ulong(i / 128) * a.x_stride + j.x_col + 128 * c + i % 128] : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint q = 0; q < Q; ++q) {
      if (o0 + q >= j.outs) break;
      float w[4];
      if (nv == 4) {
        tf_dense_weights(W, j, j.out0 + o0 + q, c, lane, w);
        for (uint r = 0; r < R; ++r) {
          const float4 x = *reinterpret_cast<const threadgroup float4*>(xs + r * 128 + 4 * lane);
          acc[q][r] = fma(w[3], x.w, fma(w[2], x.z, fma(w[1], x.y, fma(w[0], x.x, acc[q][r]))));
        }
      } else {
        tf_dense_tail(W, j, j.out0 + o0 + q, c, lane, nv, w);
        for (uint r = 0; r < R; ++r)
          for (uint n = 0; n < nv; ++n) acc[q][r] = fma(w[n], xs[r * 128 + 4 * lane + n], acc[q][r]);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint q = 0; q < Q; ++q) {
    if (o0 + q >= j.outs) break;
    for (uint r = 0; r < R; ++r) {
      const float v = tf_dense_lanes(acc[q][r]);
      if (lane != 0 || r >= rows) continue;
      const ulong at = ulong(r) * a.y_stride + j.y_col + o0 + q;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at] = v;
      else reinterpret_cast<device bfloat*>(Y)[at] = bfloat(v);
    }
  }
}

// One kernel a row capacity and rows a simdgroup; groups[g] = (job, 8 Q-row block of that job) for threadgroup g.
#ifdef TF_EXLR8_FAST_DENSE
#define TF_EXLR8_DENSE(R, Q, NAME)                                                                                       \
  kernel void NAME(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],                            \
                   const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],               \
                   constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],                                \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                  \
                   uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {                 \
    threadgroup float xs[(R <= 8 ? R * 512 : R * 256)];                                                                  \
    const uint2 at = groups[g];                                                                                        \
    tf_dense_job<R, Q>(X, W, jobs[at.x], at.y, a, Y, sg, lane, tid, xs);                                               \
  }
#else
#define TF_EXLR8_DENSE(R, Q, NAME)                                                                                       \
  kernel void NAME(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],                            \
                   const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],               \
                   constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],                                \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                  \
                   uint tid [[thread_index_in_threadgroup]], uint g [[threadgroup_position_in_grid]]) {                 \
    threadgroup float xs[R * 128];                                                                                     \
    const uint2 at = groups[g];                                                                                        \
    tf_dense_job<R, Q>(X, W, jobs[at.x], at.y, a, Y, sg, lane, tid, xs);                                               \
  }
#endif
TF_EXLR8_DENSE(1, 4, tf_exlr8_dense_1)
TF_EXLR8_DENSE(2, 4, tf_exlr8_dense_2)
TF_EXLR8_DENSE(4, 4, tf_exlr8_dense_4)
TF_EXLR8_DENSE(8, 4, tf_exlr8_dense_8)
TF_EXLR8_DENSE(16, 4, tf_exlr8_dense_16)
TF_EXLR8_DENSE(1, 1, tf_exlr8_dense_narrow_1)
TF_EXLR8_DENSE(2, 1, tf_exlr8_dense_narrow_2)
TF_EXLR8_DENSE(4, 1, tf_exlr8_dense_narrow_4)

#ifdef TF_EXLR8_FAST_DENSE
// Fast R=1 Q=2 (2 sgs = 64t, 4 outs/TG) direct-X zero-barrier GEMV: optimal on cold DRAM for x_g, q_b, wq_b!
kernel void tf_exlr8_dense_q2_1(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                uint g [[threadgroup_position_in_grid]]) {
  const uint2 at = groups[g >> 1];
  const TfDenseJob j = jobs[at.x];
  const uint o0 = 8u * at.y + 4u * (g & 1u) + 2u * sg;
  if (o0 >= j.outs) return;
  const bool active1 = (o0 + 1u) < j.outs;
  float a0 = 0.0f, a1 = 0.0f;
  if ((j.in0 & 127u) == 0u && (j.in_total & 15u) == 0u && (j.w & 15ul) == 0ul && (j.x_col & 3u) == 0u &&
      (j.ins % 512u) == 0u && (j.format == TF_FP8_BLOCK || j.format == TF_BF16 || j.format == TF_FP32)) {
    const device float4* X4 = reinterpret_cast<const device float4*>(X + j.x_col);
    if (j.format == TF_FP8_BLOCK) {
      const uint c512 = j.ins / 512u, sb_cols = (j.in_total + 127u) / 128u, sub_sb = lane >> 3;
      const device float* S = reinterpret_cast<const device float*>(W + j.s);
      const uint og0 = j.out0 + o0;
      const ulong row0 = j.w + ulong(og0) * j.in_total + j.in0, row1 = row0 + j.in_total;
      const ulong sc0 = ulong(og0 >> 7) * sb_cols + (j.in0 >> 7), sc1 = ulong((og0 + 1u) >> 7) * sb_cols + (j.in0 >> 7);
      for (uint c = 0u; c < c512; ++c) {
        const uint xo = c * 128u + lane * 4u, sb = c * 4u + sub_sb;
        const float4 x0 = X4[xo], x1 = X4[xo + 1u], x2 = X4[xo + 2u], x3 = X4[xo + 3u];
        const float s0 = S[sc0 + sb];
        const uint4 q0 = *reinterpret_cast<const device uint4*>(W + row0 + c * 512u + lane * 16u);
        a0 = fma(dot(tf_fp8x4(q0.x), x0) + dot(tf_fp8x4(q0.y), x1) +
                 dot(tf_fp8x4(q0.z), x2) + dot(tf_fp8x4(q0.w), x3), s0, a0);
        if (active1) {
          const float s1 = (sc1 == sc0) ? s0 : (S[sc1 + sb]);
          const uint4 q1 = *reinterpret_cast<const device uint4*>(W + row1 + c * 512u + lane * 16u);
          a1 = fma(dot(tf_fp8x4(q1.x), x0) + dot(tf_fp8x4(q1.y), x1) +
                   dot(tf_fp8x4(q1.z), x2) + dot(tf_fp8x4(q1.w), x3), s1, a1);
        }
      }
    } else if (j.format == TF_BF16) {
      const uint c256 = j.ins / 256u;
      const ulong r0 = j.w + 2ul * (ulong(j.out0 + o0) * j.in_total + j.in0), r1 = r0 + 2ul * j.in_total;
      for (uint c = 0u; c < c256; ++c) {
        const uint xo = c * 64u + lane * 2u;
        const float4 x0 = X4[xo], x1 = X4[xo + 1u];
        const uint4 q0 = *reinterpret_cast<const device uint4*>(W + r0 + 2ul * (c * 256u + lane * 8u));
        a0 += dot(tf_bf16x4(q0.x, q0.y), x0) + dot(tf_bf16x4(q0.z, q0.w), x1);
        if (active1) {
          const uint4 q1 = *reinterpret_cast<const device uint4*>(W + r1 + 2ul * (c * 256u + lane * 8u));
          a1 += dot(tf_bf16x4(q1.x, q1.y), x0) + dot(tf_bf16x4(q1.z, q1.w), x1);
        }
      }
    } else {
      const uint c128 = j.ins / 128u;
      const ulong in_s4 = ulong(j.in_total >> 2), in0_4 = ulong(j.in0 >> 2);
      const device float4* W4 = reinterpret_cast<const device float4*>(W + j.w);
      for (uint c = 0u; c < c128; ++c) {
        const uint xo = c * 32u + lane;
        const float4 xv = X4[xo];
        a0 += dot(W4[ulong(j.out0 + o0) * in_s4 + in0_4 + xo], xv);
        if (active1) a1 += dot(W4[ulong(j.out0 + o0 + 1u) * in_s4 + in0_4 + xo], xv);
      }
    }
  } else {
    for (uint c = 0u; c < j.ins / 128u; ++c) {
      const float4 xv = *reinterpret_cast<const device float4*>(X + j.x_col + 128u * c + 4u * lane);
      float w0[4]; tf_dense_weights(W, j, j.out0 + o0, c, lane, w0);
      a0 = fma(w0[3], xv.w, fma(w0[2], xv.z, fma(w0[1], xv.y, fma(w0[0], xv.x, a0))));
      if (active1) {
        float w1[4]; tf_dense_weights(W, j, j.out0 + o0 + 1u, c, lane, w1);
        a1 = fma(w1[3], xv.w, fma(w1[2], xv.z, fma(w1[1], xv.y, fma(w1[0], xv.x, a1))));
      }
    }
  }
  const float v0 = tf_dense_lanes(a0), v1 = active1 ? tf_dense_lanes(a1) : 0.0f;
  if (lane != 0u) return;
  const ulong y0 = ulong(j.y_col + o0);
  if (a.y_f32) {
    reinterpret_cast<device float*>(Y)[y0] = v0;
    if (active1) reinterpret_cast<device float*>(Y)[y0 + 1u] = v1;
  } else {
    reinterpret_cast<device bfloat*>(Y)[y0] = bfloat(v0);
    if (active1) reinterpret_cast<device bfloat*>(Y)[y0 + 1u] = bfloat(v1);
  }
}

#endif
// Qualification: rows [out0, out0 + outs) of job 0's matrix over its inputs as fp32, row-major, ins wide.
kernel void tf_exlr8_dense_decode(const device uchar* W [[buffer(0)]], const device TfDenseJob* jobs [[buffer(1)]],
                                  device float* out [[buffer(2)]], uint lane [[thread_index_in_simdgroup]],
                                  uint2 tg [[threadgroup_position_in_grid]]) {
  const TfDenseJob j = jobs[0];
  const uint o = tg.y, c = tg.x;
  if (o >= j.outs) return;
  // ceil(ins / 128) chunks wide: a final partial chunk stores only its inputs
  const uint nv = tf_dense_valid(tf_dense_left(j, c), lane);
  float w[4];
  if (nv == 4) tf_dense_weights(W, j, j.out0 + o, c, lane, w);
  else tf_dense_tail(W, j, j.out0 + o, c, lane, nv, w);
  for (uint n = 0; n < nv; ++n) out[ulong(o) * j.ins + 128 * c + 4 * lane + n] = w[n];
}
