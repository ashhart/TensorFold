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

// Branchless E4M3 value scaled by 2^-8 (exact in fp16 for all 256 codes; 0x7F/0xFF -> NAN).
inline float tf_e4m3_raw(uint code) {
  const ushort h = ushort(((code & 0x80u) << 8) | ((code & 0x7Fu) << 7));
  return (code & 0x7Fu) == 0x7Fu ? NAN : float(as_type<half>(h));
}

// Fast 4-byte E4M3 unpack into half4 (native f16 source operand in Apple GPU ffma32; bit-exact for all finite codes).
inline half4 tf_e4m3_h4(uint code4) {
  return half4(
      as_type<half>(ushort(((code4 & 0x80u) << 8) | ((code4 & 0x7Fu) << 7))),
      as_type<half>(ushort((((code4 >> 8) & 0x80u) << 8) | (((code4 >> 8) & 0x7Fu) << 7))),
      as_type<half>(ushort((((code4 >> 16) & 0x80u) << 8) | (((code4 >> 16) & 0x7Fu) << 7))),
      as_type<half>(ushort((((code4 >> 24) & 0x80u) << 8) | (((code4 >> 24) & 0x7Fu) << 7))));
}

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

// A threadgroup is 8 Q rows of one job (Q a simdgroup, the same sums whatever Q); inputs 128 at a time via xs.
template <uint R, uint Q>
inline void tf_dense_job(const device float* X, const device uchar* W, TfDenseJob j, uint block, constant TfDenseRows& a,
                         device uchar* Y, uint sg, uint lane, uint tid, threadgroup float* xs) {
  const uint rows = min(a.rows, R), o0 = 8 * Q * block + Q * sg;
  float acc[Q][R];
  for (uint q = 0; q < Q; ++q)
    for (uint r = 0; r < R; ++r) acc[q][r] = 0.0f;
  const uint nblk = j.ins / 128;
  const bool aligned128 = (j.ins & 127u) == 0;

  if (aligned128 && j.format == TF_FP8_BLOCK) {
    const uint sc_stride = (j.in_total + 127) / 128;
    const uint c0_sc = j.in0 / 128;
    const device float* sc_all = reinterpret_cast<const device float*>(W + j.s);
    if (R <= 8 || Q == 1) {
      // Zero-barrier L1/L2 fast path: direct float4 X loads + single block scale per 128-col chunk.
      for (uint c = 0; c < nblk; ++c) {
        const uint x_col = j.x_col + 128 * c + 4 * lane;
        const uint w_col = j.in0 + 128 * c + 4 * lane;
        float4 xv[R];
        for (uint r = 0; r < R; ++r) {
          xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
        }
        for (uint q = 0; q < Q; ++q) {
          if (o0 + q >= j.outs) break;
          const uint o = j.out0 + o0 + q;
          const uint code4 = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + w_col);
          const float s = sc_all[ulong(o / 128) * sc_stride + c0_sc + c] * 256.0f;
          const float w0 = tf_e4m3_raw(code4 & 0xFFu);
          const float w1 = tf_e4m3_raw((code4 >> 8) & 0xFFu);
          const float w2 = tf_e4m3_raw((code4 >> 16) & 0xFFu);
          const float w3 = tf_e4m3_raw((code4 >> 24) & 0xFFu);
          for (uint r = 0; r < R; ++r) {
            const float d = fma(w3, xv[r].w, fma(w2, xv[r].z, fma(w1, xv[r].y, w0 * xv[r].x)));
            acc[q][r] = fma(d, s, acc[q][r]);
          }
        }
      }
    } else {
      for (uint c = 0; c < nblk; ++c) {
        for (uint i = tid; i < R * 128; i += 256)
          xs[i] = i / 128 < rows ? X[ulong(i / 128) * a.x_stride + j.x_col + 128 * c + i % 128] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint w_col = j.in0 + 128 * c + 4 * lane;
        for (uint q = 0; q < Q; ++q) {
          if (o0 + q >= j.outs) break;
          const uint o = j.out0 + o0 + q;
          const uint code4 = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + w_col);
          const float s = sc_all[ulong(o / 128) * sc_stride + c0_sc + c] * 256.0f;
          const float w0 = tf_e4m3_raw(code4 & 0xFFu);
          const float w1 = tf_e4m3_raw((code4 >> 8) & 0xFFu);
          const float w2 = tf_e4m3_raw((code4 >> 16) & 0xFFu);
          const float w3 = tf_e4m3_raw((code4 >> 24) & 0xFFu);
          for (uint r = 0; r < R; ++r) {
            const float4 x = *reinterpret_cast<const threadgroup float4*>(xs + r * 128 + 4 * lane);
            const float d = fma(w3, x.w, fma(w2, x.z, fma(w1, x.y, w0 * x.x)));
            acc[q][r] = fma(d, s, acc[q][r]);
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
  } else if (aligned128 && j.format == TF_BF16 && (R <= 8 || Q == 1)) {
    for (uint c = 0; c < nblk; ++c) {
      const uint x_col = j.x_col + 128 * c + 4 * lane;
      const uint w_col = j.in0 + 128 * c + 4 * lane;
      float4 xv[R];
      for (uint r = 0; r < R; ++r) {
        xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
      }
      for (uint q = 0; q < Q; ++q) {
        if (o0 + q >= j.outs) break;
        const uint o = j.out0 + o0 + q;
        const uint2 bv = *reinterpret_cast<const device uint2*>(W + j.w + 2 * (ulong(o) * j.in_total + w_col));
        const float w0 = as_type<float>(bv.x << 16);
        const float w1 = as_type<float>(bv.x & 0xFFFF0000u);
        const float w2 = as_type<float>(bv.y << 16);
        const float w3 = as_type<float>(bv.y & 0xFFFF0000u);
        for (uint r = 0; r < R; ++r) {
          acc[q][r] = fma(w3, xv[r].w, fma(w2, xv[r].z, fma(w1, xv[r].y, fma(w0, xv[r].x, acc[q][r]))));
        }
      }
    }
  } else if (aligned128 && j.format == TF_FP32 && (R <= 8 || Q == 1)) {
    for (uint c = 0; c < nblk; ++c) {
      const uint x_col = j.x_col + 128 * c + 4 * lane;
      const uint w_col = j.in0 + 128 * c + 4 * lane;
      float4 xv[R];
      for (uint r = 0; r < R; ++r) {
        xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
      }
      for (uint q = 0; q < Q; ++q) {
        if (o0 + q >= j.outs) break;
        const uint o = j.out0 + o0 + q;
        const float4 wv = *reinterpret_cast<const device float4*>(W + j.w + 4 * (ulong(o) * j.in_total + w_col));
        for (uint r = 0; r < R; ++r) {
          acc[q][r] = fma(wv.w, xv[r].w, fma(wv.z, xv[r].z, fma(wv.y, xv[r].y, fma(wv.x, xv[r].x, acc[q][r]))));
        }
      }
    }
  } else {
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
TF_EXLR8_DENSE(1, 4, tf_exlr8_dense_1)
TF_EXLR8_DENSE(2, 4, tf_exlr8_dense_2)
TF_EXLR8_DENSE(4, 4, tf_exlr8_dense_4)
TF_EXLR8_DENSE(8, 4, tf_exlr8_dense_8)
TF_EXLR8_DENSE(16, 4, tf_exlr8_dense_16)
TF_EXLR8_DENSE(1, 1, tf_exlr8_dense_narrow_1)
TF_EXLR8_DENSE(2, 1, tf_exlr8_dense_narrow_2)
TF_EXLR8_DENSE(4, 1, tf_exlr8_dense_narrow_4)
TF_EXLR8_DENSE(8, 1, tf_exlr8_dense_narrow_8)
TF_EXLR8_DENSE(16, 1, tf_exlr8_dense_narrow_16)

// ZERO-TG fast path for FP8_BLOCK / BF16 / FP32: X_FIRST for R<=2 (low regs, 8 SGs), W_FIRST for R>=4 (zero spill).
template <uint R, uint Q, uint NSG, bool X_FIRST>
inline void tf_dense_fast_job(const device float* X, const device uchar* W, TfDenseJob j, uint block, constant TfDenseRows& a,
                              device uchar* Y, uint sg, uint lane) {
  const uint rows = min(a.rows, R), o0 = NSG * Q * block + Q * sg;
  float acc[Q][R];
  for (uint q = 0; q < Q; ++q)
    for (uint r = 0; r < R; ++r) acc[q][r] = 0.0f;
  const uint nblk = j.ins / 128u;

  if (j.format == TF_FP8_BLOCK) {
    const uint sc_stride = (j.in_total + 127u) / 128u;
    const uint c0_sc = j.in0 / 128u;
    const device float* sc_all = reinterpret_cast<const device float*>(W + j.s);
    if (X_FIRST) {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        float4 xv[R];
        for (uint r = 0u; r < R; ++r) {
          xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
        }
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q >= j.outs) break;
          const uint o = j.out0 + o0 + q;
          const uint code4 = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + w_col);
          const float s = sc_all[ulong(o / 128u) * sc_stride + c0_sc + c] * 256.0f;
          const half4 w = tf_e4m3_h4(code4);
          for (uint r = 0u; r < R; ++r) {
            const float d = fma(float(w.w), xv[r].w, fma(float(w.z), xv[r].z, fma(float(w.y), xv[r].y, float(w.x) * xv[r].x)));
            acc[q][r] = fma(d, s, acc[q][r]);
          }
        }
      }
    } else {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        half4 wv[Q];
        float sc[Q];
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q < j.outs) {
            const uint o = j.out0 + o0 + q;
            const uint code4 = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * j.in_total + w_col);
            sc[q] = sc_all[ulong(o / 128u) * sc_stride + c0_sc + c] * 256.0f;
            wv[q] = tf_e4m3_h4(code4);
          } else {
            wv[q] = half4(0.0h);
            sc[q] = 0.0f;
          }
        }
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
          for (uint q = 0u; q < Q; ++q) {
            const float d = fma(float(wv[q].w), xv.w, fma(float(wv[q].z), xv.z, fma(float(wv[q].y), xv.y, float(wv[q].x) * xv.x)));
            acc[q][r] = fma(d, sc[q], acc[q][r]);
          }
        }
      }
    }
  } else if (j.format == TF_BF16) {
    if (X_FIRST) {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        float4 xv[R];
        for (uint r = 0u; r < R; ++r) {
          xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
        }
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q >= j.outs) break;
          const uint o = j.out0 + o0 + q;
          const uint2 bv = *reinterpret_cast<const device uint2*>(W + j.w + 2ul * (ulong(o) * j.in_total + w_col));
          const float w0 = as_type<float>(bv.x << 16), w1 = as_type<float>(bv.x & 0xFFFF0000u);
          const float w2 = as_type<float>(bv.y << 16), w3 = as_type<float>(bv.y & 0xFFFF0000u);
          for (uint r = 0u; r < R; ++r) {
            acc[q][r] = fma(w3, xv[r].w, fma(w2, xv[r].z, fma(w1, xv[r].y, fma(w0, xv[r].x, acc[q][r]))));
          }
        }
      }
    } else {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        float4 wv[Q];
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q < j.outs) {
            const uint o = j.out0 + o0 + q;
            const uint2 bv = *reinterpret_cast<const device uint2*>(W + j.w + 2ul * (ulong(o) * j.in_total + w_col));
            wv[q] = float4(as_type<float>(bv.x << 16), as_type<float>(bv.x & 0xFFFF0000u),
                           as_type<float>(bv.y << 16), as_type<float>(bv.y & 0xFFFF0000u));
          } else {
            wv[q] = float4(0.0f);
          }
        }
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
          for (uint q = 0u; q < Q; ++q) {
            acc[q][r] = fma(wv[q].w, xv.w, fma(wv[q].z, xv.z, fma(wv[q].y, xv.y, fma(wv[q].x, xv.x, acc[q][r]))));
          }
        }
      }
    }
  } else {
    if (X_FIRST) {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        float4 xv[R];
        for (uint r = 0u; r < R; ++r) {
          xv[r] = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
        }
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q >= j.outs) break;
          const uint o = j.out0 + o0 + q;
          const float4 wv = *reinterpret_cast<const device float4*>(W + j.w + 4ul * (ulong(o) * j.in_total + w_col));
          for (uint r = 0u; r < R; ++r) {
            acc[q][r] = fma(wv.w, xv[r].w, fma(wv.z, xv[r].z, fma(wv.y, xv[r].y, fma(wv.x, xv[r].x, acc[q][r]))));
          }
        }
      }
    } else {
      for (uint c = 0u; c < nblk; ++c) {
        const uint x_col = j.x_col + 128u * c + 4u * lane;
        const uint w_col = j.in0 + 128u * c + 4u * lane;
        float4 wv[Q];
        for (uint q = 0u; q < Q; ++q) {
          if (o0 + q < j.outs) {
            const uint o = j.out0 + o0 + q;
            wv[q] = *reinterpret_cast<const device float4*>(W + j.w + 4ul * (ulong(o) * j.in_total + w_col));
          } else {
            wv[q] = float4(0.0f);
          }
        }
        for (uint r = 0u; r < R; ++r) {
          const float4 xv = (r < rows) ? *reinterpret_cast<const device float4*>(X + ulong(r) * a.x_stride + x_col) : float4(0.0f);
          for (uint q = 0u; q < Q; ++q) {
            acc[q][r] = fma(wv[q].w, xv.w, fma(wv[q].z, xv.z, fma(wv[q].y, xv.y, fma(wv[q].x, xv.x, acc[q][r]))));
          }
        }
      }
    }
  }
  for (uint q = 0u; q < Q; ++q) {
    if (o0 + q >= j.outs) break;
    for (uint r = 0u; r < R; ++r) {
      const float v = tf_dense_lanes(acc[q][r]);
      if (lane != 0u || r >= rows) continue;
      const ulong at = ulong(r) * a.y_stride + j.y_col + o0 + q;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[at] = v;
      else reinterpret_cast<device bfloat*>(Y)[at] = bfloat(v);
    }
  }
}

#define TF_EXLR8_DENSE_FAST(R, Q, NSG, XF, NAME)                                                                         \
  [[max_total_threads_per_threadgroup(NSG * 32)]]                                                                        \
  kernel void NAME(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],                             \
                   const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],                \
                   constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],                                 \
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],                  \
                   uint g [[threadgroup_position_in_grid]]) {                                                            \
    const uint2 at = groups[g];                                                                                          \
    tf_dense_fast_job<R, Q, NSG, XF>(X, W, jobs[at.x], at.y, a, Y, sg, lane);                                            \
  }
// 32-output groups (Q=4, 8 SGs = 256 threads, zero TG) — e.g. lm_head
TF_EXLR8_DENSE_FAST(1, 4, 8, true,  tf_exlr8_dense_fast_1)
TF_EXLR8_DENSE_FAST(2, 4, 8, true,  tf_exlr8_dense_fast_2)
TF_EXLR8_DENSE_FAST(4, 4, 8, false, tf_exlr8_dense_fast_4)
TF_EXLR8_DENSE_FAST(8, 4, 8, false, tf_exlr8_dense_fast_8)
// 8-output groups: R=1,2 use Q=1 8-SG X_FIRST (max occupancy); R=4,8 use Q=2 4-SG W_FIRST (zero spill)
TF_EXLR8_DENSE_FAST(1, 1, 8, true,  tf_exlr8_dense_fast_narrow_1)
TF_EXLR8_DENSE_FAST(2, 1, 8, true,  tf_exlr8_dense_fast_narrow_2)
TF_EXLR8_DENSE_FAST(4, 2, 4, false, tf_exlr8_dense_fast_narrow_4)
TF_EXLR8_DENSE_FAST(8, 2, 4, false, tf_exlr8_dense_fast_narrow_8)
// 8-output small-grid groups (e.g. router: 32 TGs) at R=4,8: Q=1 8-SG fills all 80 cores!
TF_EXLR8_DENSE_FAST(4, 1, 8, false, tf_exlr8_dense_fast_narrow8_4)
TF_EXLR8_DENSE_FAST(8, 1, 8, false, tf_exlr8_dense_fast_narrow8_8)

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
