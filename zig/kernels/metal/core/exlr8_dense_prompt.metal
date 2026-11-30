// EXLR8 dense matrices for prompt rows on the tensor units (after exlr8_dense.metal): weights exact in bf16, bf16 rows.
#include "../nax.h"

constant constexpr int TF_DR = 32;
constant constexpr int TF_DLD = 128 + 8;
constant constexpr int TF_DWLD = 16 + 8;

// Output o's eight weights at inputs i .. i + 7 as exact bf16 values; a format's per-group scale is left out.
inline void tf_dense_codes(const device uchar* W, TfDenseJob j, uint o, uint i, thread float (&w)[8]) {
  switch (j.format) {
    case TF_INT4: {
      const uint q = *reinterpret_cast<const device uint*>(W + j.w + ulong(o) * (j.in_total / 2) + i / 2);
      for (uint n = 0; n < 8; ++n) w[n] = float(int((q >> (4 * n)) & 15u) - 8);
      break;
    }
    case TF_INT4_IN: {
      const ulong g = ulong(i / 128) * j.out_total + o;
      const uint q = *reinterpret_cast<const device uint*>(W + j.w + g * 64 + (i % 128) / 2);
      for (uint n = 0; n < 8; ++n) w[n] = float(int((q >> (4 * n)) & 15u) - 8);
      break;
    }
    case TF_BF16: {
      const uint4 q = *reinterpret_cast<const device uint4*>(W + j.w + 2 * (ulong(o) * j.in_total + i));
      const uint u[4] = {q.x, q.y, q.z, q.w};
      for (uint n = 0; n < 4; ++n) w[2 * n] = as_type<float>(u[n] << 16), w[2 * n + 1] = as_type<float>(u[n] & 0xFFFF0000u);
      break;
    }
    default: {
      const uint2 q = *reinterpret_cast<const device uint2*>(W + j.w + ulong(o) * j.in_total + i);
      // MXFP8's power-of-two scale keeps an E4M3 value exact in bf16; FP8 block and row scales come after the sums
      const float s = j.format == TF_MXFP8 ? as_type<float>(uint(W[j.s + ulong(o) * (j.in_total / 32) + i / 32]) << 23) : 1.0f;
      for (uint n = 0; n < 8; ++n) w[n] = tf_e4m3(((n < 4 ? q.x : q.y) >> (8 * (n % 4))) & 0xFFu) * s;
      break;
    }
  }
}

// The inputs a scale covers (the sums are scaled at each group's end) and the scale of output o's group at input i.
inline uint tf_dense_group(TfDenseJob j) {
  return j.format == TF_INT4 || j.format == TF_INT4_IN ? 32u : j.format == TF_FP8_BLOCK ? 128u : j.ins;
}
inline float tf_dense_scale(const device uchar* W, TfDenseJob j, uint o, uint i) {
  switch (j.format) {
    case TF_INT4: return float(*reinterpret_cast<const device half*>(W + j.s + 2 * (ulong(o) * (j.in_total / 32) + i / 32)));
    case TF_INT4_IN: {
      const ulong g = ulong(i / 128) * j.out_total + o;
      return float(*reinterpret_cast<const device half*>(W + j.s + 2 * (g * 4 + (i % 128) / 32)));
    }
    case TF_FP8_BLOCK: return reinterpret_cast<const device float*>(W + j.s)[ulong(o / 128) * ((j.in_total + 127) / 128) + i / 128];
    case TF_FP8_ROW: return reinterpret_cast<const device float*>(W + j.s)[o];
    default: return 1.0f;
  }
}

// groups[g] = (job, 32-output block); a threadgroup's two simdgroups take 16 outputs each for 32 rows (grid y).
kernel void tf_exlr8_dense_prompt(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                  const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                  constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                  uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup bfloat xs[TF_DR * TF_DLD];
  threadgroup bfloat ws[2 * 16 * TF_DWLD];
  const uint2 at = groups[tg.x];
  const TfDenseJob j = jobs[at.x];
  const uint row0 = TF_DR * tg.y, rows = min(uint(TF_DR), a.rows - row0), o0 = 32 * at.y + 16 * sg, G = tf_dense_group(j);
  // New formats retain FP32 values and the lane kernel's FMA and reduction order for every prompt row.
  if ((j.format & 131072u) || (j.format & 4096u) || j.format == 8u || j.format == 264u || j.format == 13u || j.format == 9u) {
    for (uint q = 0; q < 16u && o0 + q < j.outs; ++q) {
      for (uint row = 0; row < rows; ++row) {
        float sum = 0.0f;
        for (uint c = 0; c < (j.ins + 127u) / 128u; ++c) {
          const uint nv = tf_dense_valid(tf_dense_left(j, c), lane);
          float w[4];
          const device float* x = X + ulong(row0 + row) * a.x_stride + j.x_col + 128u * c + 4u * lane;
          if (nv == 4u) {
            tf_dense_weights(W, j, j.out0 + o0 + q, c, lane, w);
            sum = fma(w[3], x[3], fma(w[2], x[2], fma(w[1], x[1], fma(w[0], x[0], sum))));
          } else {
            // a final partial chunk, as the lane kernel: only the lane's inputs below ins
            tf_dense_tail(W, j, j.out0 + o0 + q, c, lane, nv, w);
            for (uint n = 0; n < nv; ++n) sum = fma(w[n], x[n], sum);
          }
        }
        sum = tf_dense_lanes(sum);
        if (lane == 0) {
          const ulong y = ulong(row0 + row) * a.y_stride + j.y_col + o0 + q;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[y] = sum;
          else reinterpret_cast<device bfloat*>(Y)[y] = bfloat(sum);
        }
      }
    }
    return;
  }
  const short2 home = tfp::frag_home(ushort(lane));
  threadgroup bfloat* w16 = ws + sg * 16 * TF_DWLD;
  tfp::frag<float> total[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
  for (uint c = 0; c < j.ins / 128; ++c) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < TF_DR * 128; i += 64) {
      const uint rr = i / 128;
      xs[rr * TF_DLD + i % 128] = rr < rows ? bfloat(X[ulong(row0 + rr) * a.x_stride + j.x_col + 128 * c + i % 128]) : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint kk = 0; kk < 8; ++kk) {
      const uint o = lane / 2, i = j.in0 + 128 * c + 16 * kk + 8 * (lane % 2);
      float w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
      if (o0 + o < j.outs) tf_dense_codes(W, j, j.out0 + o0 + o, i, w);
      for (uint n = 0; n < 8; ++n) w16[o * TF_DWLD + 8 * (lane % 2) + n] = bfloat(w[n]);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<bfloat> wt, x0, x1;
      tfp::frag_get(wt, w16, TF_DWLD, 0, 0, home);
      tfp::frag_get_t(x0, xs, TF_DLD, 0, 16 * kk, home);
      tfp::frag_get_t(x1, xs, TF_DLD, 16, 16 * kk, home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      simdgroup_barrier(mem_flags::mem_threadgroup);
      const uint done = 128 * c + 16 * kk + 16;
      if (done % G == 0 || done == j.ins) {
        for (short e = 0; e < 8; ++e) {
          const uint oo = o0 + home.y + (e >> 2) * 8;
          const float s = oo < j.outs ? tf_dense_scale(W, j, j.out0 + oo, j.in0 + done - 1) : 0.0f;
          for (uint h = 0; h < 2; ++h) total[h][e] = fma(s, part[h][e], total[h][e]), part[h][e] = 0.0f;
        }
      }
    }
  }
  for (uint h = 0; h < 2; ++h)
    for (short e = 0; e < 8; ++e) {
      const uint oo = o0 + home.y + (e >> 2) * 8, r = 16 * h + home.x + TF_COL(e);
      if (oo >= j.outs || r >= rows) continue;
      const ulong y = ulong(row0 + r) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[y] = total[h][e];
      else reinterpret_cast<device bfloat*>(Y)[y] = bfloat(total[h][e]);
    }
}

inline void tf_dp_get_bf(thread tfp::frag<bfloat>& f, const threadgroup bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  tfp::frag_get_tg(f, p, ld, r, c, home);
#else
  tfp::frag_get(f, p, ld, r, c, home);
#endif
}
inline void tf_dp_get_t_bf(thread tfp::frag<bfloat>& f, const threadgroup bfloat* p, int ld, int r, int c, short2 home) {
#ifndef TF_SIMD_FRAGS
  tfp::frag_get_tg(f, p, ld, r, c, home);
#else
  tfp::frag_get_t(f, p, ld, r, c, home);
#endif
}

inline bfloat4 tf_e4m3_to_bf4(uint q) {
  const ushort h0 = ushort(((q & 0x80u) << 8) | ((q & 0x7Fu) << 7));
  const ushort h1 = ushort((((q >> 8) & 0x80u) << 8) | (((q >> 8) & 0x7Fu) << 7));
  const ushort h2 = ushort((((q >> 16) & 0x80u) << 8) | (((q >> 16) & 0x7Fu) << 7));
  const ushort h3 = ushort((((q >> 24) & 0x80u) << 8) | (((q >> 24) & 0x7Fu) << 7));
  return bfloat4(bfloat(as_type<half>(h0)), bfloat(as_type<half>(h1)), bfloat(as_type<half>(h2)), bfloat(as_type<half>(h3)));
}

// High-throughput 4-simdgroup BM=64, BN=32, BK=32 NAX prefill for FP8_BLOCK (falls back to generic per-format path).
kernel void tf_exlr8_dense_prompt_64(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                     const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                     constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                     uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  constexpr int BM = 64, XLD = 136, WLD = 40;
  threadgroup bfloat xs[BM * XLD];
  threadgroup bfloat ws[2 * 16 * WLD];
  const uint2 at = groups[tg.x];
  const TfDenseJob j = jobs[at.x];
  const uint row0 = BM * tg.y;
  if (row0 >= a.rows) return;
  const uint rows = min(uint(BM), a.rows - row0);
  const uint sg_n = sg & 1u, sg_m = sg >> 1;
  const uint o0 = 32u * at.y + 16u * sg_n;
  const short2 home = tfp::frag_home(ushort(lane));
  threadgroup bfloat* w32 = ws + sg_n * 16 * WLD;
  tfp::frag<float> total[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};

  if (j.format == TF_FP8_BLOCK && (j.out0 & 15u) == 0u) {
    const uint sc_stride = (j.in_total + 127u) / 128u;
    const uint c0_sc = j.in0 / 128u;
    const device float* sc_all = reinterpret_cast<const device float*>(W + j.s);
    const uint r8 = lane >> 2, c4 = lane & 3u;
    const uint o_loc = sg_m * 8u + r8;
    const bool o_ok = (o0 + o_loc) < j.outs;
    const ulong w_row_off = j.w + ulong(j.out0 + o0 + o_loc) * j.in_total;
    const ulong sc_row_off = ulong((j.out0 + o0) / 128u) * sc_stride + c0_sc;

    for (uint c = 0u; c < j.ins / 128u; ++c) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      TF_UNROLL
      for (uint k = 0u; k < 16u; ++k) {
        const uint idx = tid + k * 128u;
        const uint rr = idx >> 5, cc = (idx & 31u) << 2;
        const float4 xv = (rr < rows) ? *reinterpret_cast<const device float4*>(X + ulong(row0 + rr) * a.x_stride + j.x_col + 128u * c + cc) : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4*>(xs + rr * XLD + cc) = bfloat4(xv);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
      for (uint k32 = 0u; k32 < 4u; ++k32) {
        const uint i_abs = j.in0 + 128u * c + 32u * k32 + 8u * c4;
        bfloat4 b0 = bfloat4(bfloat(0.0f)), b1 = bfloat4(bfloat(0.0f));
        if (o_ok) {
          const uint2 q = *reinterpret_cast<const device uint2*>(W + w_row_off + i_abs);
          b0 = tf_e4m3_to_bf4(q.x);
          b1 = tf_e4m3_to_bf4(q.y);
        }
        *reinterpret_cast<threadgroup bfloat4*>(w32 + o_loc * WLD + 8u * c4) = b0;
        *reinterpret_cast<threadgroup bfloat4*>(w32 + o_loc * WLD + 8u * c4 + 4u) = b1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int r_off = int(sg_m * 32u);
        const int c_off = int(32u * k32);
        TF_UNROLL
        for (int kk = 0; kk < 2; ++kk) {
          tfp::frag<bfloat> wt, x0, x1;
          tf_dp_get_bf(wt, w32, WLD, 0, 16 * kk, home);
          tf_dp_get_t_bf(x0, xs, XLD, r_off, c_off + 16 * kk, home);
          tf_dp_get_t_bf(x1, xs, XLD, r_off + 16, c_off + 16 * kk, home);
          tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
      const float s = sc_all[sc_row_off + c] * 256.0f;
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        total[0][e] = fma(s, part[0][e], total[0][e]);
        total[1][e] = fma(s, part[1][e], total[1][e]);
      }
    }
  } else {
    const uint G = tf_dense_group(j);
    tfp::frag<float> part[2] = {tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};
    for (uint c = 0u; c < j.ins / 128u; ++c) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint k = 0u; k < 16u; ++k) {
        const uint idx = tid + k * 128u;
        const uint rr = idx >> 5, cc = (idx & 31u) << 2;
        const float4 xv = (rr < rows) ? *reinterpret_cast<const device float4*>(X + ulong(row0 + rr) * a.x_stride + j.x_col + 128u * c + cc) : float4(0.0f);
        *reinterpret_cast<threadgroup bfloat4*>(xs + rr * XLD + cc) = bfloat4(xv);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk = 0u; kk < 8u; ++kk) {
        if (sg_m == 0u) {
          const uint o = lane / 2u, i = j.in0 + 128u * c + 16u * kk + 8u * (lane % 2u);
          float w[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
          if (o0 + o < j.outs) tf_dense_codes(W, j, j.out0 + o0 + o, i, w);
          for (uint n = 0u; n < 8u; ++n) w32[o * WLD + 8u * (lane % 2u) + n] = bfloat(w[n]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tfp::frag<bfloat> wt, x0, x1;
        tf_dp_get_bf(wt, w32, WLD, 0, 0, home);
        tf_dp_get_t_bf(x0, xs, XLD, int(sg_m * 32u), int(16u * kk), home);
        tf_dp_get_t_bf(x1, xs, XLD, int(sg_m * 32u + 16u), int(16u * kk), home);
        tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint done = 128u * c + 16u * kk + 16u;
        if (done % G == 0u || done == j.ins) {
          for (short e = 0; e < 8; ++e) {
            const uint oo = o0 + home.y + (e >> 2) * 8u;
            const float s = oo < j.outs ? tf_dense_scale(W, j, j.out0 + oo, j.in0 + done - 1u) : 0.0f;
            for (uint h = 0u; h < 2u; ++h) total[h][e] = fma(s, part[h][e], total[h][e]), part[h][e] = 0.0f;
          }
        }
      }
    }
  }

  for (uint h = 0u; h < 2u; ++h)
    for (short e = 0; e < 8; ++e) {
      const uint oo = o0 + home.y + (e >> 2) * 8u, r = sg_m * 32u + 16u * h + home.x + TF_COL(e);
      if (oo >= j.outs || r >= rows) continue;
      const ulong y = ulong(row0 + r) * a.y_stride + j.y_col + oo;
      if (a.y_f32) reinterpret_cast<device float*>(Y)[y] = total[h][e];
      else reinterpret_cast<device bfloat*>(Y)[y] = bfloat(total[h][e]);
    }
}

#ifndef TF_SIMD_FRAGS
// Zero-TG 8-SG BM=64 BN=128 NAX prefill for FP8_BLOCK/BF16 (each SG owns a 32x32 output tile in registers).
[[max_total_threads_per_threadgroup(256)]]
kernel void tf_exlr8_dense_prompt_nax(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                      const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                      constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                      uint2 tg [[threadgroup_position_in_grid]]) {
  const uint tg_r0 = 64u * tg.y;
  if (tg_r0 >= a.rows) return;
  const uint2 at = groups[tg.x];
  const TfDenseJob j = jobs[at.x];
  const uint sg_m = sg >> 2, sg_n = sg & 3u;
  const uint r0 = tg_r0 + 32u * sg_m;
  const uint o0 = 128u * at.y + 32u * sg_n;
  const bool live = (r0 < a.rows) && (o0 < j.outs);
  const bool full_m = (r0 + 32u <= a.rows);
  const bool full_n = (o0 + 32u <= j.outs);
  const short2 home = tfp::frag_home(ushort(lane));

  tfp::frag<float> total[2][2];
  TF_UNROLL
  for (short m = 0; m < 2; ++m) {
    total[m][0] = tfp::frag<float>(0.0f);
    total[m][1] = tfp::frag<float>(0.0f);
  }

  const uint nblk = j.ins / 128u;
  if (j.format == TF_FP8_BLOCK) {
    const uint sc_stride = (j.in_total + 127u) / 128u;
    const uint c0_sc = j.in0 / 128u;
    const device float* sc_all = reinterpret_cast<const device float*>(W + j.s);
    const ulong sc_row_off = ulong((j.out0 + o0) / 128u) * sc_stride + c0_sc;

    if (full_m && full_n) {
      const device float* x_m0 = X + ulong(r0 + uint(home.y)) * a.x_stride + j.x_col + uint(home.x);
      const device float* x_m1 = x_m0 + 16ul * a.x_stride;
      const device uchar* w_n0 = W + j.w + ulong(j.out0 + o0 + uint(home.y)) * j.in_total + j.in0 + uint(home.x);
      const device uchar* w_n1 = w_n0 + 16ul * j.in_total;
      const ulong x_s8 = 8ul * a.x_stride;
      const ulong w_s8 = 8ul * j.in_total;

      for (uint c = 0u; c < nblk; ++c) {
        threadgroup_barrier(mem_flags::mem_none);
        const float s = sc_all[sc_row_off + c] * 256.0f;
        const uint k_base = 128u * c;
        TF_UNROLL
        for (uint k16 = 0u; k16 < 8u; ++k16) {
          const uint koff = k_base + 16u * k16;
          const float4 x0a = *reinterpret_cast<const device float4*>(x_m0 + koff) * s;
          const float4 x0b = *reinterpret_cast<const device float4*>(x_m0 + x_s8 + koff) * s;
          const float4 x1a = *reinterpret_cast<const device float4*>(x_m1 + koff) * s;
          const float4 x1b = *reinterpret_cast<const device float4*>(x_m1 + x_s8 + koff) * s;
          const uint q0a = *reinterpret_cast<const device uint*>(w_n0 + koff);
          const uint q0b = *reinterpret_cast<const device uint*>(w_n0 + w_s8 + koff);
          const uint q1a = *reinterpret_cast<const device uint*>(w_n1 + koff);
          const uint q1b = *reinterpret_cast<const device uint*>(w_n1 + w_s8 + koff);
          const tfp::frag<bfloat> x0 = tfp::frag<bfloat>(bfloat4(x0a), bfloat4(x0b));
          const tfp::frag<bfloat> x1 = tfp::frag<bfloat>(bfloat4(x1a), bfloat4(x1b));
          const tfp::frag<bfloat> w0 = tfp::frag<bfloat>(tf_e4m3_to_bf4(q0a), tf_e4m3_to_bf4(q0b));
          const tfp::frag<bfloat> w1 = tfp::frag<bfloat>(tf_e4m3_to_bf4(q1a), tf_e4m3_to_bf4(q1b));
          tfp::mma_16x32<false, true>(total[0][0], total[0][1], x0, w0, w1);
          tfp::mma_16x32<false, true>(total[1][0], total[1][1], x1, w0, w1);
        }
      }
    } else {
      for (uint c = 0u; c < nblk; ++c) {
        threadgroup_barrier(mem_flags::mem_none);
        if (!live) continue;
        const float s = sc_all[sc_row_off + c] * 256.0f;
        const uint k_base = 128u * c;
        for (uint k16 = 0u; k16 < 8u; ++k16) {
          const uint koff = k_base + 16u * k16 + uint(home.x);
          tfp::frag<bfloat> xf[2], wf[2];
          TF_UNROLL
          for (short m = 0; m < 2; ++m) {
            const uint ra = r0 + 16u * uint(m) + uint(home.y);
            const uint rb = ra + 8u;
            const bfloat4 xa = (ra < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(X + ulong(ra) * a.x_stride + j.x_col + koff) * s) : bfloat4(bfloat(0.0f));
            const bfloat4 xb = (rb < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(X + ulong(rb) * a.x_stride + j.x_col + koff) * s) : bfloat4(bfloat(0.0f));
            xf[m] = tfp::frag<bfloat>(xa, xb);
          }
          TF_UNROLL
          for (short n = 0; n < 2; ++n) {
            const uint oa = o0 + 16u * uint(n) + uint(home.y);
            const uint ob = oa + 8u;
            const bfloat4 wa = (oa < j.outs) ? tf_e4m3_to_bf4(*reinterpret_cast<const device uint*>(W + j.w + ulong(j.out0 + oa) * j.in_total + j.in0 + koff)) : bfloat4(bfloat(0.0f));
            const bfloat4 wb = (ob < j.outs) ? tf_e4m3_to_bf4(*reinterpret_cast<const device uint*>(W + j.w + ulong(j.out0 + ob) * j.in_total + j.in0 + koff)) : bfloat4(bfloat(0.0f));
            wf[n] = tfp::frag<bfloat>(wa, wb);
          }
          tfp::mma_16x32<false, true>(total[0][0], total[0][1], xf[0], wf[0], wf[1]);
          tfp::mma_16x32<false, true>(total[1][0], total[1][1], xf[1], wf[0], wf[1]);
        }
      }
    }
  } else {
    // TF_BF16 / TF_FP32 direct NAX path.
    const bool is_f32 = (j.format == TF_FP32);
    const device bfloat* Wb = reinterpret_cast<const device bfloat*>(W + j.w);
    const device float* Wf = reinterpret_cast<const device float*>(W + j.w);
    for (uint c = 0u; c < nblk; ++c) {
      threadgroup_barrier(mem_flags::mem_none);
      if (!live) continue;
      const uint k_base = 128u * c;
      for (uint k16 = 0u; k16 < 8u; ++k16) {
        const uint koff = k_base + 16u * k16 + uint(home.x);
        tfp::frag<bfloat> xf[2], wf[2];
        TF_UNROLL
        for (short m = 0; m < 2; ++m) {
          const uint ra = r0 + 16u * uint(m) + uint(home.y);
          const uint rb = ra + 8u;
          const bfloat4 xa = (ra < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(X + ulong(ra) * a.x_stride + j.x_col + koff)) : bfloat4(bfloat(0.0f));
          const bfloat4 xb = (rb < a.rows) ? bfloat4(*reinterpret_cast<const device float4*>(X + ulong(rb) * a.x_stride + j.x_col + koff)) : bfloat4(bfloat(0.0f));
          xf[m] = tfp::frag<bfloat>(xa, xb);
        }
        TF_UNROLL
        for (short n = 0; n < 2; ++n) {
          const uint oa = o0 + 16u * uint(n) + uint(home.y);
          const uint ob = oa + 8u;
          bfloat4 wa = bfloat4(bfloat(0.0f)), wb = bfloat4(bfloat(0.0f));
          if (oa < j.outs) {
            const ulong wo = ulong(j.out0 + oa) * j.in_total + j.in0 + koff;
            wa = is_f32 ? bfloat4(*reinterpret_cast<const device float4*>(Wf + wo)) : *reinterpret_cast<const device bfloat4*>(Wb + wo);
          }
          if (ob < j.outs) {
            const ulong wo = ulong(j.out0 + ob) * j.in_total + j.in0 + koff;
            wb = is_f32 ? bfloat4(*reinterpret_cast<const device float4*>(Wf + wo)) : *reinterpret_cast<const device bfloat4*>(Wb + wo);
          }
          wf[n] = tfp::frag<bfloat>(wa, wb);
        }
        tfp::mma_16x32<false, true>(total[0][0], total[0][1], xf[0], wf[0], wf[1]);
        tfp::mma_16x32<false, true>(total[1][0], total[1][1], xf[1], wf[0], wf[1]);
      }
    }
  }

  if (!live) return;
  if (full_m && full_n && a.y_f32) {
    device float* Yf = reinterpret_cast<device float*>(Y);
    TF_UNROLL
    for (short m = 0; m < 2; ++m) {
      const ulong row_a = ulong(r0 + 16u * uint(m) + uint(home.y)) * a.y_stride + j.y_col;
      const ulong row_b = row_a + 8ul * a.y_stride;
      TF_UNROLL
      for (short n = 0; n < 2; ++n) {
        const uint col = o0 + 16u * uint(n) + uint(home.x);
        *reinterpret_cast<device float4*>(Yf + row_a + col) = float4(total[m][n][0], total[m][n][1], total[m][n][2], total[m][n][3]);
        *reinterpret_cast<device float4*>(Yf + row_b + col) = float4(total[m][n][4], total[m][n][5], total[m][n][6], total[m][n][7]);
      }
    }
  } else {
    TF_UNROLL
    for (short m = 0; m < 2; ++m) {
      TF_UNROLL
      for (short n = 0; n < 2; ++n) {
        TF_UNROLL
        for (short e = 0; e < 8; ++e) {
          const uint r = r0 + 16u * uint(m) + uint(home.y) + uint(e >> 2) * 8u;
          const uint oo = o0 + 16u * uint(n) + uint(home.x) + uint(e & 3);
          if (r >= a.rows || oo >= j.outs) continue;
          const ulong y = ulong(r) * a.y_stride + j.y_col + oo;
          if (a.y_f32) reinterpret_cast<device float*>(Y)[y] = total[m][n][e];
          else reinterpret_cast<device bfloat*>(Y)[y] = bfloat(total[m][n][e]);
        }
      }
    }
  }
}
#else
kernel void tf_exlr8_dense_prompt_nax(const device float* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
                                      const device TfDenseJob* jobs [[buffer(2)]], const device uint2* groups [[buffer(3)]],
                                      constant TfDenseRows& a [[buffer(4)]], device uchar* Y [[buffer(5)]],
                                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                                      uint2 tg [[threadgroup_position_in_grid]]) {
  (void)X; (void)W; (void)jobs; (void)groups; (void)a; (void)Y; (void)sg; (void)lane; (void)tg;
}
#endif
