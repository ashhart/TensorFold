// Opt-in dense Metal 4 NAX INT8 (W*A8) EXL3 prefill kernels over K-contiguous repacked trellis slabs (2.0..8.0 bpw).
#include <metal_stdlib>
#pragma METAL fp contract(off)
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

constant constexpr float TF_EXL3_I8_HSCALE = 0.08838834764831845f;

struct TfExl3NaxI8QuantArgs {
  uint rows, k, su_signs, has_input_ids;
  ulong x_stride;
};

struct TfExl3NaxI8DecodeArgs {
  uint k, n_start, n_count, pad0;
};

struct TfExl3NaxI8MatmulArgs {
  uint rows, k, n_start, n_count;
  uint sv_signs, has_bias, output_f32, has_output_ids;
  float w_scale;
  uint pad0;
  ulong y_stride;
};

// Contiguous 4-element Walsh-Hadamard H_128 (lane l holds [4l..4l+3]), algebraically identical to tf_exl3_hadamard.
inline void tf_exl3_i8_had128(thread float (&v)[4], uint lane) {
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
  #pragma unroll
  for (uint s = 1u; s < 32u; s <<= 1u) {
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(s));
      v[j] = (lane & s) ? peer - v[j] : v[j] + peer;
    }
  }
}

inline half4 tf_exl3_i8_scale4(const device ushort* p, uint idx, uint signs) {
  if (!signs) return half4(*reinterpret_cast<const device packed_half4*>(p + idx));
  const uint bits = (p[idx >> 4] >> (idx & 15u)) & 15u;
  return half4((bits & 1u) ? -1.0h : 1.0h, (bits & 2u) ? -1.0h : 1.0h,
               (bits & 4u) ? -1.0h : 1.0h, (bits & 8u) ? -1.0h : 1.0h);
}

inline float4 tf_exl3_i8_load_bf16_4(const device bfloat* x, ulong off) {
  const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(
      reinterpret_cast<const device ushort*>(x) + off));
  return float4(as_type<bfloat4>(u));
}

inline char4 tf_exl3_i8_quant4(thread const float (&r)[4], float inv) {
  return char4(int8_t(clamp(rint(r[0] * inv), -127.0f, 127.0f)),
               int8_t(clamp(rint(r[1] * inv), -127.0f, 127.0f)),
               int8_t(clamp(rint(r[2] * inv), -127.0f, 127.0f)),
               int8_t(clamp(rint(r[3] * inv), -127.0f, 127.0f)));
}

// Fused H_128 input rotation + per-row dynamic INT8 quant (K % 128 == 0; 1-pass K <= 8192, 2-pass wider K).
[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_i8_rot_quant(
    const device bfloat* X [[buffer(0)]],
    const device ushort* SU [[buffer(1)]],
    device int8_t* XQ [[buffer(2)]],
    device float* XS [[buffer(3)]],
    constant TfExl3NaxI8QuantArgs& a [[buffer(4)]],
    const device uint* input_ids [[buffer(5)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float sm[8];
  threadgroup uint bad_sg[8];
  if (tg >= a.rows) return;
  const uint src_row = a.has_input_ids ? input_ids[tg] : tg;
  const ulong src = ulong(src_row) * a.x_stride;
  const uint nb = a.k >> 7;
  const bool fast = nb <= 64u;
  float reg[8][4];
  float m = 0.0f;
  bool lane_bad = false;
  uint slot = 0u;
  for (uint b = sg; b < nb; b += 8u, ++slot) {
    const uint k0 = b * 128u + lane * 4u;
    const float4 p4 = tf_exl3_i8_load_bf16_4(X, src + k0) * float4(tf_exl3_i8_scale4(SU, k0, a.su_signs));
    float v[4] = {p4.x, p4.y, p4.z, p4.w};
    tf_exl3_i8_had128(v, lane);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
      if (!isfinite(v[i])) lane_bad = true;
      if (fast) reg[slot][i] = v[i];
      m = max(m, abs(v[i]));
    }
  }
  m = simd_max(m);
  const bool sg_bad = simd_any(lane_bad);
  if (lane == 0u) { sm[sg] = m; bad_sg[sg] = sg_bad ? 1u : 0u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float row_max = 0.0f;
  uint any_bad = 0u;
  #pragma unroll
  for (uint s = 0u; s < 8u; ++s) {
    row_max = max(row_max, sm[s]);
    any_bad |= bad_sg[s];
  }
  const bool row_bad = (any_bad != 0u) || !isfinite(row_max);
  device int8_t* xq = XQ + ulong(tg) * a.k;
  if (row_bad) {
    for (uint b = sg; b < nb; b += 8u)
      *reinterpret_cast<device char4*>(xq + b * 128u + lane * 4u) = char4(1);
    if (sg == 0u && lane == 0u) XS[tg] = NAN;
    return;
  }
  const float raw_inv = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
  const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
  if (fast) {
    slot = 0u;
    for (uint b = sg; b < nb; b += 8u, ++slot)
      *reinterpret_cast<device char4*>(xq + b * 128u + lane * 4u) = tf_exl3_i8_quant4(reg[slot], inv);
  } else {
    for (uint b = sg; b < nb; b += 8u) {
      const uint k0 = b * 128u + lane * 4u;
      const float4 p4 = tf_exl3_i8_load_bf16_4(X, src + k0) * float4(tf_exl3_i8_scale4(SU, k0, a.su_signs));
      float v[4] = {p4.x, p4.y, p4.z, p4.w};
      tf_exl3_i8_had128(v, lane);
      *reinterpret_cast<device char4*>(xq + k0) = tf_exl3_i8_quant4(v, inv);
    }
  }
  if (sg == 0u && lane == 0u) XS[tg] = (row_max / 127.0f) * TF_EXL3_I8_HSCALE;
}

// Uniform signed int8 quantization of mul1 codebook: exact range [-128..127] with scale 4 * fp16(0x1EEE).
inline int8_t tf_exl3_i8_mul1(ushort s) {
  const uint x = uint(s) * 0x83DCD12Du;
  const uint t = (x & 0x00FF00FFu) + ((x >> 8u) & 0x00FF00FFu);
  const ushort2 p = as_type<ushort2>(t);
  return int8_t(int((uint(p.x) + uint(p.y) + 3u) >> 2u) - 128);
}

// Uniform signed int8 quantization of mcg codebook: +5 FP16 exponent shift (x32) fits [-126..126], scale 1/32.
inline int8_t tf_exl3_i8_mcg(ushort s) {
  const uint x = (((uint(s) * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u) + 0x14001400u;
  const half2 p = as_type<half2>(x);
  return int8_t(rint(p.x + p.y));
}

template <uint B>
inline ushort tf_exl3_i8_ext16(uint w0, uint w1, uint w2) {
  constexpr uint wi = B >> 5, bo = B & 31u;
  const uint hi = (wi == 0u) ? w0 : (wi == 1u ? w1 : w2);
  const uint lo = (wi == 0u) ? w1 : w2;
  if constexpr (bo <= 16u) return ushort(hi >> (16u - bo));
  else return ushort(uint(as_type<ulong>(uint2(lo, hi)) >> (48u - bo)));
}

// Decodes N-slice of K-contiguous repacked EXL3 trellis into W8[n_count, K] with coalesced u32 writes.
template <uint H, bool IS_MCG>
inline void tf_exl3_i8_decode_w8_impl(
    const device uchar* trellis_k, device int8_t* W8, constant TfExl3NaxI8DecodeArgs& a,
    uint2 tg, ushort sg, ushort lane, threadgroup uint* smem) {
  constexpr uint W32 = 4u * H, RING = 128u * H, TILE_B = 32u * H, O1 = (H + 1u) >> 1, U4S = 2u * H;
  const uint K = a.k, k_tiles = K >> 4;
  const uint kt = tg.y * 8u + uint(sg);
  if (tg.x * 32u >= a.n_count || kt >= k_tiles) return;
  const uint np_src = (a.n_start >> 5) + tg.x;
  const device uchar* tp = trellis_k + (ulong(np_src) * ulong(k_tiles) + ulong(kt)) * ulong(TILE_B);

  uint s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u, rs = 0u;
  if constexpr (H != 8u && H != 16u) {
    threadgroup uint* st = smem + uint(sg) * (2u * W32);
    const device uint4* rp = reinterpret_cast<const device uint4*>(tp);
    threadgroup uint4* sp = reinterpret_cast<threadgroup uint4*>(st);
    if (U4S >= 32u || lane < U4S) sp[lane] = rp[lane];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (H == 4u) {
      const uint bit = (16u * uint(lane) + 498u) & 511u;
      s0 = bit >> 5; s1 = (s0 + 1u) & 15u; rs = 32u - (bit & 31u);
    } else {
      const uint start0 = (4u * H * uint(lane) + (H >> 1) + RING - 16u) % RING;
      s0 = start0 >> 5; rs = 32u - (start0 & 31u);
      s1 = (s0 + 1u == W32) ? 0u : (s0 + 1u);
      s2 = (s1 + 1u == W32) ? 0u : (s1 + 1u);
      s3 = (s2 + 1u == W32) ? 0u : (s2 + 1u);
    }
  }

  const uint col_lo = uint(lane) >> 2, col_hi = col_lo + 8u, rk = (uint(lane) & 3u) * 2u;
  const uint n_dst = tg.x * 32u, k_base = kt * 16u;
  auto emit_sub = [&](uint w0, uint w1, uint w2, uint sub_col) {
    auto pair_u16 = [&](ushort sa, ushort sb) -> ushort {
      int8_t va, vb;
      if constexpr (IS_MCG) { va = tf_exl3_i8_mcg(sa); vb = tf_exl3_i8_mcg(sb); }
      else { va = tf_exl3_i8_mul1(sa); vb = tf_exl3_i8_mul1(sb); }
      return as_type<ushort>(char2(va, vb));
    };
    const ushort lo0 = pair_u16(tf_exl3_i8_ext16<0u>(w0, w1, w2), tf_exl3_i8_ext16<O1>(w0, w1, w2));
    const ushort lo1 = pair_u16(tf_exl3_i8_ext16<H>(w0, w1, w2), tf_exl3_i8_ext16<H + O1>(w0, w1, w2));
    const ushort hi0 = pair_u16(tf_exl3_i8_ext16<2u * H>(w0, w1, w2), tf_exl3_i8_ext16<2u * H + O1>(w0, w1, w2));
    const ushort hi1 = pair_u16(tf_exl3_i8_ext16<3u * H>(w0, w1, w2), tf_exl3_i8_ext16<3u * H + O1>(w0, w1, w2));
    const ushort lo0_p = simd_shuffle_xor(lo0, 1);
    const ushort lo1_p = simd_shuffle_xor(lo1, 1);
    const ushort hi0_p = simd_shuffle_xor(hi0, 1);
    const ushort hi1_p = simd_shuffle_xor(hi1, 1);
    if ((lane & 1u) == 0u) {
      const uint c0 = n_dst + sub_col + col_lo;
      const uint c1 = n_dst + sub_col + col_hi;
      *reinterpret_cast<device uint*>(W8 + ulong(c0) * K + k_base + rk)      = uint(lo0) | (uint(lo0_p) << 16u);
      *reinterpret_cast<device uint*>(W8 + ulong(c0) * K + k_base + rk + 8u) = uint(lo1) | (uint(lo1_p) << 16u);
      *reinterpret_cast<device uint*>(W8 + ulong(c1) * K + k_base + rk)      = uint(hi0) | (uint(hi0_p) << 16u);
      *reinterpret_cast<device uint*>(W8 + ulong(c1) * K + k_base + rk + 8u) = uint(hi1) | (uint(hi1_p) << 16u);
    }
  };

  if constexpr (H == 8u) {
    const device uint* p = reinterpret_cast<const device uint*>(tp);
    const ushort prev = ushort((lane + 31u) & 31u), next = ushort((lane + 1u) & 31u);
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint a1 = p[sub * 32u + lane];
      const uint a0 = simd_shuffle(a1, prev);
      const uint a2 = simd_shuffle(a1, next);
      emit_sub(uint(as_type<ulong>(uint2(a1, a0)) >> 12u), uint(as_type<ulong>(uint2(a2, a1)) >> 12u), 0u, sub * 16u);
    }
  } else if constexpr (H == 16u) {
    const device uint2* p = reinterpret_cast<const device uint2*>(tp);
    const ushort prev = ushort((lane + 31u) & 31u), next = ushort((lane + 1u) & 31u);
    for (uint sub = 0u; sub < 2u; ++sub) {
      const uint2 a12 = p[sub * 32u + lane];
      const uint a0 = simd_shuffle(a12.y, prev);
      const uint a3 = simd_shuffle(a12.x, next);
      emit_sub(uint(as_type<ulong>(uint2(a12.x, a0)) >> 8u), uint(as_type<ulong>(uint2(a12.y, a12.x)) >> 8u),
               uint(as_type<ulong>(uint2(a3, a12.y)) >> 8u), sub * 16u);
    }
  } else {
    threadgroup uint* st = smem + uint(sg) * (2u * W32);
    for (uint sub = 0u; sub < 2u; ++sub) {
      const threadgroup uint* t = st + sub * W32;
      const uint a0 = t[s0], a1 = t[s1];
      const uint w0 = uint(as_type<ulong>(uint2(a1, a0)) >> rs);
      uint w1 = 0u, w2 = 0u;
      if constexpr (H > 4u) {
        const uint a2 = t[s2];
        w1 = uint(as_type<ulong>(uint2(a2, a1)) >> rs);
        if constexpr (H > 12u) {
          const uint a3 = t[s3];
          w2 = uint(as_type<ulong>(uint2(a3, a2)) >> rs);
        }
      }
      emit_sub(w0, w1, w2, sub * 16u);
    }
  }
}

#define TF_EXL3_I8_DEC_SMEM(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_i8_decode_##NAME( \
      const device uchar* W [[buffer(0)]], device int8_t* W8 [[buffer(1)]], \
      constant TfExl3NaxI8DecodeArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { \
    threadgroup uint sm[8u * 8u * (H)]; \
    tf_exl3_i8_decode_w8_impl<(H), (MCG)>(W, W8, a, tg, sg, ln, sm); \
  }

#define TF_EXL3_I8_DEC_SHUF(NAME, H, MCG) \
  [[kernel, max_total_threads_per_threadgroup(256)]] void tf_exl3_nax_i8_decode_##NAME( \
      const device uchar* W [[buffer(0)]], device int8_t* W8 [[buffer(1)]], \
      constant TfExl3NaxI8DecodeArgs& a [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]], \
      ushort sg [[simdgroup_index_in_threadgroup]], ushort ln [[thread_index_in_simdgroup]]) { \
    tf_exl3_i8_decode_w8_impl<(H), (MCG)>(W, W8, a, tg, sg, ln, nullptr); \
  }

TF_EXL3_I8_DEC_SMEM(mul1_4,  4u,  false)
TF_EXL3_I8_DEC_SMEM(mcg_4,   4u,  true)
TF_EXL3_I8_DEC_SMEM(mul1_5,  5u,  false)
TF_EXL3_I8_DEC_SMEM(mcg_5,   5u,  true)
TF_EXL3_I8_DEC_SMEM(mul1_6,  6u,  false)
TF_EXL3_I8_DEC_SMEM(mcg_6,   6u,  true)
TF_EXL3_I8_DEC_SMEM(mul1_7,  7u,  false)
TF_EXL3_I8_DEC_SMEM(mcg_7,   7u,  true)
TF_EXL3_I8_DEC_SHUF(mul1_8,  8u,  false)
TF_EXL3_I8_DEC_SHUF(mcg_8,   8u,  true)
TF_EXL3_I8_DEC_SMEM(mul1_10, 10u, false)
TF_EXL3_I8_DEC_SMEM(mcg_10,  10u, true)
TF_EXL3_I8_DEC_SMEM(mul1_12, 12u, false)
TF_EXL3_I8_DEC_SMEM(mcg_12,  12u, true)
TF_EXL3_I8_DEC_SMEM(mul1_14, 14u, false)
TF_EXL3_I8_DEC_SMEM(mcg_14,  14u, true)
TF_EXL3_I8_DEC_SHUF(mul1_16, 16u, false)
TF_EXL3_I8_DEC_SHUF(mcg_16,  16u, true)
#undef TF_EXL3_I8_DEC_SMEM
#undef TF_EXL3_I8_DEC_SHUF

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
// Metal 4 NAX INT8 matmul2d(64, 128, dynamic_length) with L2 swizzle, scalar acc scatter, and fused H_128 rot_out.
template <int NSG>
inline void tf_exl3_nax_i8_mm64_impl(
    const device int8_t* XQ, const device float* XS, const device int8_t* W8,
    const device ushort* SV, const device half* BIAS, device uchar* OUT,
    constant TfExl3NaxI8MatmulArgs& a, const device uint* output_ids,
    uint tg_x, ushort sg, ushort lane, threadgroup float* S) {
  using namespace mpp::tensor_ops;
  const uint tm_n = (a.rows + 63u) >> 6, tn_n = a.n_count >> 7;
  if (tg_x >= tm_n * tn_n) return;
  const uint gi = tg_x / (8u * tn_n);
  const uint m_base = gi * 8u;
  const uint grp = min(8u, tm_n - m_base);
  const uint rr = tg_x - gi * (8u * tn_n);
  const uint tm = m_base + (rr % grp), tn = rr / grp;
  const uint m0 = tm * 64u, n_local = tn * 128u, n0 = a.n_start + n_local, K = a.k;
  const uint rows_rem = min(64u, a.rows - m0);
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tA(
      const_cast<device int8_t*>(XQ + ulong(m0) * K), dextents<int32_t, 2>(int(K), int(rows_rem)));
  tensor<device int8_t, dextents<int32_t, 2>, tensor_inline> tB(
      const_cast<device int8_t*>(W8 + ulong(n_local) * K), dextents<int32_t, 2>(int(K), 128));
  constexpr auto desc = matmul2d_descriptor(
      64, 128, dynamic_length_v<int>, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto acc = op.template get_destination_cooperative_tensor<decltype(tA), decltype(tB), int32_t>();
  op.run(tA, tB, acc);
  const uint col = uint(lane) * 4u, n = n0 + col;
  const float4 sv = float4(tf_exl3_i8_scale4(SV, n, a.sv_signs));
  const float4 bias = a.has_bias
      ? float4(half4(*reinterpret_cast<const device packed_half4*>(BIAS + n))) : float4(0.0f);
  for (uint rb = 0u; rb < 64u; rb += 32u) {
    if (rb >= rows_rem) break;
    if (rb > 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
      if (!acc.is_valid_element(i)) continue;
      const auto at = acc.get_multidimensional_index(i);
      const uint lr = uint(at[1]);
      if (lr >= rb && lr < rb + 32u) S[(lr - rb) * 128u + uint(at[0])] = float(acc[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint ri = uint(sg); ri < 32u; ri += uint(NSG)) {
      const uint row = m0 + rb + ri;
      if (row >= a.rows) continue;
      const float sc = XS[row] * a.w_scale;
      const float4 s4 = (*reinterpret_cast<const threadgroup float4*>(S + ri * 128u + col)) * sc;
      float v[4] = {s4.x, s4.y, s4.z, s4.w};
      tf_exl3_i8_had128(v, lane);
      float4 o = (float4(v[0], v[1], v[2], v[3]) * TF_EXL3_I8_HSCALE) * sv;
      if (a.has_bias) o += bias;
      const uint dst_row = a.has_output_ids ? output_ids[row] : row;
      const ulong at = ulong(dst_row) * a.y_stride + n;
      if (a.output_f32) {
        *reinterpret_cast<device packed_float4*>(reinterpret_cast<device float*>(OUT) + at) = packed_float4(o);
      } else {
        const bfloat4 bo = bfloat4(bfloat(o.x), bfloat(o.y), bfloat(o.z), bfloat(o.w));
        *reinterpret_cast<device packed_ushort4*>(reinterpret_cast<device ushort*>(OUT) + at) =
            packed_ushort4(as_type<ushort4>(bo));
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_nax_i8_mm64_4sg(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device int8_t* W8 [[buffer(2)]], const device ushort* SV [[buffer(3)]],
    const device half* BIAS [[buffer(4)]], device uchar* OUT [[buffer(5)]],
    constant TfExl3NaxI8MatmulArgs& a [[buffer(6)]], const device uint* oids [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort ln [[thread_index_in_simdgroup]]) {
  threadgroup float S[32u * 128u];
  tf_exl3_nax_i8_mm64_impl<4>(XQ, XS, W8, SV, BIAS, OUT, a, oids, tg, sg, ln, S);
}

[[kernel, max_total_threads_per_threadgroup(256)]]
void tf_exl3_nax_i8_mm64_8sg(
    const device int8_t* XQ [[buffer(0)]], const device float* XS [[buffer(1)]],
    const device int8_t* W8 [[buffer(2)]], const device ushort* SV [[buffer(3)]],
    const device half* BIAS [[buffer(4)]], device uchar* OUT [[buffer(5)]],
    constant TfExl3NaxI8MatmulArgs& a [[buffer(6)]], const device uint* oids [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort ln [[thread_index_in_simdgroup]]) {
  threadgroup float S[32u * 128u];
  tf_exl3_nax_i8_mm64_impl<8>(XQ, XS, W8, SV, BIAS, OUT, a, oids, tg, sg, ln, S);
}
#endif
