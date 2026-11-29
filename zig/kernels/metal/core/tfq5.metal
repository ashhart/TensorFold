// TensorFold TFQ5 (1.5..5.0 bpw Weyl-Golden-Angle Gaussian Trellis) Metal Split-K decode and BM=64 NAX prefill.
#include "../nax.h"
using namespace metal;

struct TfTfq5Params {
  uint M, N, C, ldx;
  uint ldo, rate_x2, split_k, flags;
};

union TfTfq5PromptSm {
  struct {
    half xs[64 * 136];
    half ws[8 * 16 * 24];
  } mm;
  float zs[32 * 128];
};

// Orthonormal Sylvester FWHT-128 across 32 lanes (lane owns contiguous elements [4*lane .. 4*lane + 3]).
inline void tfq5_fwht128_simd4(thread float4& v, uint lane) {
  TF_UNROLL
  for (ushort d = 1; d <= 16; d <<= 1) {
    const float ox = simd_shuffle_xor(v.x, d);
    const float oy = simd_shuffle_xor(v.y, d);
    const float oz = simd_shuffle_xor(v.z, d);
    const float ow = simd_shuffle_xor(v.w, d);
    const bool lo = (lane & d) == 0u;
    v.x = lo ? (v.x + ox) : (ox - v.x);
    v.y = lo ? (v.y + oy) : (oy - v.y);
    v.z = lo ? (v.z + oz) : (oz - v.z);
    v.w = lo ? (v.w + ow) : (ow - v.w);
  }
  const float a0 = v.x + v.y, b0 = v.x - v.y;
  const float a1 = v.z + v.w, b1 = v.z - v.w;
  constexpr float inv = 0.08838834764831845f;
  v = float4((a0 + a1) * inv, (b0 + b1) * inv, (a0 - a1) * inv, (b0 - b1) * inv);
}

inline float4 tfq5_load4_x(const device uchar* x, ulong off, uint in_f32) {
  if (in_f32) return *reinterpret_cast<const device float4*>(reinterpret_cast<const device float*>(x) + off);
  const device bfloat* p = reinterpret_cast<const device bfloat*>(x) + off;
  return float4(float(p[0]), float(p[1]), float(p[2]), float(p[3]));
}

inline float4 tfq5_mul_half4(float4 v, const device half* vec, uint off, bool enabled) {
  if (!enabled) return v;
  const half4 h = *reinterpret_cast<const device half4*>(vec + off);
  return v * float4(h);
}

inline void tfq5_store4_y(device uchar* y, ulong off, float4 v, uint out_f32) {
  if (out_f32) {
    *reinterpret_cast<device float4*>(reinterpret_cast<device float*>(y) + off) = v;
    return;
  }
  device bfloat* p = reinterpret_cast<device bfloat*>(y) + off;
  p[0] = bfloat(v.x);
  p[1] = bfloat(v.y);
  p[2] = bfloat(v.z);
  p[3] = bfloat(v.w);
}

template <uint RATE_X2>
inline uint tfq5_vw(const device uint* tw, uint idx) {
  constexpr uint nwords = 4u * RATE_X2;
  if (idx == 0u) return 0x5A5Au;
  return (idx <= nwords) ? tw[idx - 1u] : 0u;
}

template <uint RATE_X2>
inline uint3 tfq5_load_words(const device uint* tw, uint lane) {
  constexpr uint k_even = RATE_X2 >> 1;
  const uint widx = (16u + 4u * lane * RATE_X2 + k_even) >> 5;
  return uint3(tfq5_vw<RATE_X2>(tw, widx), tfq5_vw<RATE_X2>(tw, widx + 1u), tfq5_vw<RATE_X2>(tw, widx + 2u));
}

template <uint RATE_X2>
inline void tfq5_unpack_lut(uint3 t, uint lane, constant half* lut2048, thread half (&w)[8]) {
  constexpr uint k_even = RATE_X2 >> 1;
  constexpr uint k_odd = (RATE_X2 + 1u) >> 1;
  const uint off = (16u + 4u * lane * RATE_X2 + k_even) & 31u;
  const ulong hi = (ulong(t.x) << 32) | ulong(t.y);
  const ulong bits = off ? ((hi << off) | (ulong(t.z) >> (32u - off))) : hi;
  TF_UNROLL
  for (uint pair = 0u; pair < 4u; ++pair) {
    const uint s_e = uint((bits >> (48u - pair * RATE_X2)) & 0xFFFFul);
    const uint s_o = uint((bits >> (48u - pair * RATE_X2 - k_odd)) & 0xFFFFul);
    w[2u * pair] = lut2048[(s_e * 0x61C88647u) >> 21];
    w[2u * pair + 1u] = lut2048[(s_o * 0x61C88647u) >> 21];
  }
}

// Batched input su * FWHT-128 -> fp16 x_rot for BM=64 NAX prefill.
kernel void tf_tfq5_fwht_x(
    const device uchar* X [[buffer(0)]], const device half* su [[buffer(1)]],
    device half* x_rot [[buffer(2)]], constant TfTfq5Params& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint bc = tg.x, row = tg.y;
  const uint col = bc * 128u + lane * 4u;
  float4 v = tfq5_load4_x(X, ulong(row) * p.ldx + col, (p.flags >> 2) & 1u);
  v = tfq5_mul_half4(v, su, col, (p.flags & 1u) != 0u);
  tfq5_fwht128_simd4(v, lane);
  *reinterpret_cast<device half4*>(x_rot + ulong(row) * p.C + col) = half4(v);
}

// Fixed-order Split-K reducer + orthonormal FWHT-128 + optional sv epilogue.
kernel void tf_tfq5_reduce_sv(
    const device float* partials [[buffer(0)]], const device half* sv [[buffer(1)]],
    device uchar* Y [[buffer(2)]], constant TfTfq5Params& p [[buffer(3)]],
    uint lane [[thread_index_in_simdgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  const uint br = tg.x, row = tg.y, nbr = p.N >> 7;
  const ulong base = (ulong(row) * nbr + br) * p.split_k * 128ul + lane * 4u;
  float4 acc = float4(0.0f);
  for (uint s = 0u; s < p.split_k; ++s) {
    acc += *reinterpret_cast<const device float4*>(partials + base + ulong(s) * 128ul);
  }
  tfq5_fwht128_simd4(acc, lane);
  const uint col = br * 128u + lane * 4u;
  acc = tfq5_mul_half4(acc, sv, col, (p.flags & 2u) != 0u);
  tfq5_store4_y(Y, ulong(row) * p.ldo + col, acc, (p.flags >> 3) & 1u);
}

// Split-K Metal decode using constant half* lut2048 so small-R projections saturate all GPU cores.
template <uint RATE_X2, uint R>
inline void tfq5_decode_splitk_impl(
    const device uint* words, const device half* scales, constant half* lut2048,
    const device half* su, const device half* sv, const device uchar* X,
    device uchar* Y, device float* partials, constant TfTfq5Params& p,
    threadgroup float* s_xrot, threadgroup float* s_yrot,
    ulong row_word_base, uint sg, uint lane, uint3 tg) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint bw = 64u * tw;

  const uint br = tg.x, split_id = tg.y, row0 = tg.z * R;
  const uint rows = min(p.M - row0, R);
  const uint nbr = p.N >> 7, nbc = p.C >> 7;
  const uint bc_per = (nbc + p.split_k - 1u) / p.split_k;
  const uint bc0 = min(split_id * bc_per, nbc);
  const uint bc1 = min(bc0 + bc_per, nbc);
  const uint g = lane >> 2, t = lane & 3u;
  const bool has_su = (p.flags & 1u) != 0u, has_sv = (p.flags & 2u) != 0u;
  const uint in_f32 = (p.flags >> 2) & 1u, out_f32 = (p.flags >> 3) & 1u;

  float acc_lo[R], acc_hi[R];
  TF_UNROLL
  for (uint i = 0u; i < R; ++i) {
    acc_lo[i] = 0.0f;
    acc_hi[i] = 0.0f;
  }

  for (uint bc = bc0; bc < bc1; ++bc) {
    if (sg < R) {
      float4 vx = float4(0.0f);
      if (sg < rows) {
        const uint col = bc * 128u + lane * 4u;
        vx = tfq5_load4_x(X, ulong(row0 + sg) * p.ldx + col, in_f32);
        vx = tfq5_mul_half4(vx, su, col, has_su);
        tfq5_fwht128_simd4(vx, lane);
      }
      *reinterpret_cast<threadgroup float4*>(s_xrot + sg * 128u + lane * 4u) = vx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong blk_idx = ulong(br) * nbc + bc;
    const device uint* blk_w = words + row_word_base + ulong(bc) * bw;
    const float fsc = float(scales[blk_idx]);
    float blo[R], bhi[R];
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      blo[i] = 0.0f;
      bhi[i] = 0.0f;
    }

    uint3 next_w = tfq5_load_words<RATE_X2>(blk_w + sg * tw, lane);
    TF_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, lane);
      half w[8];
      tfq5_unpack_lut<RATE_X2>(cur_w, lane, lut2048, w);
      TF_UNROLL
      for (uint i = 0u; i < R; ++i) {
        const threadgroup float* xp = s_xrot + i * 128u + tc8 * 16u + 2u * t;
        const float2 x01 = *reinterpret_cast<const threadgroup float2*>(xp);
        const float2 x89 = *reinterpret_cast<const threadgroup float2*>(xp + 8u);
        blo[i] = fma(float(w[3]), x89.y, fma(float(w[2]), x89.x, fma(float(w[1]), x01.y, fma(float(w[0]), x01.x, blo[i]))));
        bhi[i] = fma(float(w[7]), x89.y, fma(float(w[6]), x89.x, fma(float(w[5]), x01.y, fma(float(w[4]), x01.x, bhi[i]))));
      }
    }
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      acc_lo[i] = fma(blo[i], fsc, acc_lo[i]);
      acc_hi[i] = fma(bhi[i], fsc, acc_hi[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  TF_UNROLL
  for (uint i = 0u; i < R; ++i) {
    acc_lo[i] += simd_shuffle_xor(acc_lo[i], ushort(1));
    acc_lo[i] += simd_shuffle_xor(acc_lo[i], ushort(2));
    acc_hi[i] += simd_shuffle_xor(acc_hi[i], ushort(1));
    acc_hi[i] += simd_shuffle_xor(acc_hi[i], ushort(2));
  }

  if (p.split_k > 1u) {
    if (t == 0u) {
      TF_UNROLL
      for (uint i = 0u; i < R; ++i) {
        if (i < rows) {
          const ulong pbase = ((ulong(row0 + i) * nbr + br) * p.split_k + split_id) * 128ul;
          partials[pbase + sg * 16u + g] = acc_lo[i];
          partials[pbase + sg * 16u + g + 8u] = acc_hi[i];
        }
      }
    }
    return;
  }

  if (t == 0u) {
    TF_UNROLL
    for (uint i = 0u; i < R; ++i) {
      s_yrot[i * 128u + sg * 16u + g] = acc_lo[i];
      s_yrot[i * 128u + sg * 16u + g + 8u] = acc_hi[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg < rows) {
    float4 vy = *reinterpret_cast<const threadgroup float4*>(s_yrot + sg * 128u + lane * 4u);
    tfq5_fwht128_simd4(vy, lane);
    const uint col = br * 128u + lane * 4u;
    vy = tfq5_mul_half4(vy, sv, col, has_sv);
    tfq5_store4_y(Y, ulong(row0 + sg) * p.ldo + col, vy, out_f32);
  }
}

// BM=64, BN=128 NAX prefill (double EXLR8's BM=32) fitting in 23.5 KiB union threadgroup memory.
template <uint RATE_X2>
inline void tfq5_prompt_nax_impl(
    const device uint* words, const device half* scales, constant half* lut2048,
    const device half* sv, const device half* x_rot, device uchar* Y,
    constant TfTfq5Params& p, threadgroup TfTfq5PromptSm& sm,
    ulong row_word_base, uint sg, uint lane, uint tid, uint2 tg) {
  constexpr uint tw = 4u * RATE_X2;
  constexpr uint bw = 64u * tw;
  constexpr int PLD = 136;
  constexpr int WLD = 24;

  const uint br = tg.x, m0 = tg.y * 64u;
  const uint nbc = p.C >> 7;
  const short2 home = tfp::frag_home(ushort(lane));
  const bool has_sv = (p.flags & 2u) != 0u;
  const uint out_f32 = (p.flags >> 3) & 1u;
  threadgroup half* w16 = sm.mm.ws + sg * 16 * WLD;

  tfp::frag<float> total[4] = {
      tfp::frag<float>(0.0f), tfp::frag<float>(0.0f), tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};

  for (uint bc = 0u; bc < nbc; ++bc) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint i = 0u; i < 8u; ++i) {
      const uint chunk = tid + i * 256u;
      const uint r = chunk >> 5, c4 = (chunk & 31u) << 2;
      half4 v = half4(0.0h);
      if (m0 + r < p.M) {
        v = *reinterpret_cast<const device half4*>(x_rot + ulong(m0 + r) * p.C + bc * 128u + c4);
      }
      *reinterpret_cast<threadgroup half4*>(sm.mm.xs + r * PLD + c4) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong blk_idx = ulong(br) * nbc + bc;
    const device uint* blk_w = words + row_word_base + ulong(bc) * bw;
    tfp::frag<float> part[4] = {
        tfp::frag<float>(0.0f), tfp::frag<float>(0.0f), tfp::frag<float>(0.0f), tfp::frag<float>(0.0f)};

    uint3 next_w = tfq5_load_words<RATE_X2>(blk_w + sg * tw, lane);
    TF_UNROLL
    for (uint tc8 = 0u; tc8 < 8u; ++tc8) {
      const uint3 cur_w = next_w;
      if (tc8 < 7u) next_w = tfq5_load_words<RATE_X2>(blk_w + (8u * (tc8 + 1u) + sg) * tw, lane);
      half w[8];
      tfq5_unpack_lut<RATE_X2>(cur_w, lane, lut2048, w);
      TF_UNROLL
      for (uint n = 0u; n < 8u; ++n) {
        const uint in = 2u * (lane & 3u) + (n & 1u) + 8u * ((n >> 1) & 1u);
        const uint out = (lane >> 2) + 8u * (n >> 2);
        w16[out * WLD + in] = w[n];
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      tfp::frag<half> wt, x0, x1, x2, x3;
      tfp::frag_get(wt, w16, WLD, 0, 0, home);
      tfp::frag_get_t(x0, sm.mm.xs, PLD, 0, int(16u * tc8), home);
      tfp::frag_get_t(x1, sm.mm.xs, PLD, 16, int(16u * tc8), home);
      tfp::mma_16x32<false, true>(part[0], part[1], wt, x0, x1);
      tfp::frag_get_t(x2, sm.mm.xs, PLD, 32, int(16u * tc8), home);
      tfp::frag_get_t(x3, sm.mm.xs, PLD, 48, int(16u * tc8), home);
      tfp::mma_16x32<false, true>(part[2], part[3], wt, x2, x3);
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float fsc = float(scales[blk_idx]);
    TF_UNROLL
    for (uint h = 0u; h < 4u; ++h) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) total[h][e] = fma(fsc, part[h][e], total[h][e]);
    }
  }

  const uint out_col = br * 128u + lane * 4u;
  TF_UNROLL
  for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint h = 0u; h < 2u; ++h) {
      TF_UNROLL
      for (short e = 0; e < 8; ++e) {
        const uint out = 16u * sg + uint(home.y) + uint((e >> 2) * 8);
        const uint row = 16u * h + uint(home.x) + uint(TF_COL(e));
        sm.zs[row * 128u + out] = total[2u * half_idx + h][e];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TF_UNROLL
    for (uint k = 0u; k < 4u; ++k) {
      const uint r = sg + 8u * k;
      const uint gr = m0 + half_idx * 32u + r;
      if (gr < p.M) {
        float4 vy = *reinterpret_cast<const threadgroup float4*>(sm.zs + r * 128u + lane * 4u);
        tfq5_fwht128_simd4(vy, lane);
        vy = tfq5_mul_half4(vy, sv, out_col, has_sv);
        tfq5_store4_y(Y, ulong(gr) * p.ldo + out_col, vy, out_f32);
      }
    }
  }
}

#define DEFINE_TFQ5_METAL_RATE(R) \
kernel void tf_tfq5_decode1_r##R( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    constant half* lut2048 [[buffer(2)]], const device half* su [[buffer(3)]], \
    const device half* sv [[buffer(4)]], const device uchar* X [[buffer(5)]], \
    device uchar* Y [[buffer(6)]], device float* partials [[buffer(7)]], \
    constant TfTfq5Params& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float s_xrot[128]; \
  threadgroup float s_yrot[128]; \
  const ulong row_w = ulong(tg.x) * (p.C >> 7) * (256ul * R); \
  tfq5_decode_splitk_impl<R, 1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); \
} \
kernel void tf_tfq5_decode4_r##R( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    constant half* lut2048 [[buffer(2)]], const device half* su [[buffer(3)]], \
    const device half* sv [[buffer(4)]], const device uchar* X [[buffer(5)]], \
    device uchar* Y [[buffer(6)]], device float* partials [[buffer(7)]], \
    constant TfTfq5Params& p [[buffer(8)]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint3 tg [[threadgroup_position_in_grid]]) { \
  threadgroup float s_xrot[4 * 128]; \
  threadgroup float s_yrot[4 * 128]; \
  const ulong row_w = ulong(tg.x) * (p.C >> 7) * (256ul * R); \
  tfq5_decode_splitk_impl<R, 4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); \
} \
kernel void tf_tfq5_prompt_nax_r##R( \
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]], \
    constant half* lut2048 [[buffer(2)]], const device half* sv [[buffer(3)]], \
    const device half* x_rot [[buffer(4)]], device uchar* Y [[buffer(5)]], \
    constant TfTfq5Params& p [[buffer(6)]], uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]], \
    uint2 tg [[threadgroup_position_in_grid]]) { \
  threadgroup TfTfq5PromptSm sm; \
  const ulong row_w = ulong(tg.x) * (p.C >> 7) * (256ul * R); \
  tfq5_prompt_nax_impl<R>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); \
}

DEFINE_TFQ5_METAL_RATE(3)
DEFINE_TFQ5_METAL_RATE(4)
DEFINE_TFQ5_METAL_RATE(5)
DEFINE_TFQ5_METAL_RATE(6)
DEFINE_TFQ5_METAL_RATE(7)
DEFINE_TFQ5_METAL_RATE(8)
DEFINE_TFQ5_METAL_RATE(9)
DEFINE_TFQ5_METAL_RATE(10)

// Per-128-row-block mixed rate (FLAG_PER_ROWBLK_RATE) Split-K decode (R=1, R=4) and BM=64 NAX prefill.
kernel void tf_tfq5_decode1_mixed(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    constant half* lut2048 [[buffer(2)]], const device half* su [[buffer(3)]],
    const device half* sv [[buffer(4)]], const device uchar* X [[buffer(5)]],
    device uchar* Y [[buffer(6)]], device float* partials [[buffer(7)]],
    constant TfTfq5Params& p [[buffer(8)]], const device uchar* rowblk_rates [[buffer(9)]],
    const device ulong* rowblk_word_offs [[buffer(10)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float s_xrot[128];
  threadgroup float s_yrot[128];
  const uint r2 = uint(rowblk_rates[tg.x]);
  const ulong row_w = rowblk_word_offs[tg.x];
  switch (r2) {
    case 3u:  tfq5_decode_splitk_impl<3,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 4u:  tfq5_decode_splitk_impl<4,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 5u:  tfq5_decode_splitk_impl<5,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 6u:  tfq5_decode_splitk_impl<6,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 7u:  tfq5_decode_splitk_impl<7,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 8u:  tfq5_decode_splitk_impl<8,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 9u:  tfq5_decode_splitk_impl<9,  1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 10u: tfq5_decode_splitk_impl<10, 1>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    default: break;
  }
}

kernel void tf_tfq5_decode4_mixed(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    constant half* lut2048 [[buffer(2)]], const device half* su [[buffer(3)]],
    const device half* sv [[buffer(4)]], const device uchar* X [[buffer(5)]],
    device uchar* Y [[buffer(6)]], device float* partials [[buffer(7)]],
    constant TfTfq5Params& p [[buffer(8)]], const device uchar* rowblk_rates [[buffer(9)]],
    const device ulong* rowblk_word_offs [[buffer(10)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint3 tg [[threadgroup_position_in_grid]]) {
  threadgroup float s_xrot[4 * 128];
  threadgroup float s_yrot[4 * 128];
  const uint r2 = uint(rowblk_rates[tg.x]);
  const ulong row_w = rowblk_word_offs[tg.x];
  switch (r2) {
    case 3u:  tfq5_decode_splitk_impl<3,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 4u:  tfq5_decode_splitk_impl<4,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 5u:  tfq5_decode_splitk_impl<5,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 6u:  tfq5_decode_splitk_impl<6,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 7u:  tfq5_decode_splitk_impl<7,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 8u:  tfq5_decode_splitk_impl<8,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 9u:  tfq5_decode_splitk_impl<9,  4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    case 10u: tfq5_decode_splitk_impl<10, 4>(words, scales, lut2048, su, sv, X, Y, partials, p, s_xrot, s_yrot, row_w, sg, lane, tg); break;
    default: break;
  }
}

kernel void tf_tfq5_prompt_nax_mixed(
    const device uint* words [[buffer(0)]], const device half* scales [[buffer(1)]],
    constant half* lut2048 [[buffer(2)]], const device half* sv [[buffer(3)]],
    const device half* x_rot [[buffer(4)]], device uchar* Y [[buffer(5)]],
    constant TfTfq5Params& p [[buffer(6)]], const device uchar* rowblk_rates [[buffer(7)]],
    const device ulong* rowblk_word_offs [[buffer(8)]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint tid [[thread_index_in_threadgroup]], uint2 tg [[threadgroup_position_in_grid]]) {
  threadgroup TfTfq5PromptSm sm;
  const uint r2 = uint(rowblk_rates[tg.x]);
  const ulong row_w = rowblk_word_offs[tg.x];
  switch (r2) {
    case 3u:  tfq5_prompt_nax_impl<3>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 4u:  tfq5_prompt_nax_impl<4>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 5u:  tfq5_prompt_nax_impl<5>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 6u:  tfq5_prompt_nax_impl<6>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 7u:  tfq5_prompt_nax_impl<7>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 8u:  tfq5_prompt_nax_impl<8>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 9u:  tfq5_prompt_nax_impl<9>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    case 10u: tfq5_prompt_nax_impl<10>(words, scales, lut2048, sv, x_rot, Y, p, sm, row_w, sg, lane, tid, tg); break;
    default: break;
  }
}
