#include <metal_stdlib>
using namespace metal;
#if __METAL_VERSION__ >= 400
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define SIOQ_HAS_NAX 1
#else
#define SIOQ_HAS_NAX 0
#endif

struct ExpertPtrs {
  device const uchar* w1p;
  device const uchar* w1s;
  device const uchar* w3p;
  device const uchar* w3s;
  device const uchar* w2p;
  device const uchar* w2s;
};

struct MixedExpertMeta {
  ulong data_rel_off;
  ulong scale_rel_off;
  uint rate_q4;
  uint pad0;
};

struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
struct UpArgs {
  uint hidden, inter, experts, topk;
  uint rate_q4_w1, rate_q4_w3, state_bits;
  float limit;
  ulong per_expert_data_w1, per_expert_data_w3;
  uint per_expert_scale_w1, per_expert_scale_w3;
  uint tier_w1, tier_w3, cb_w1, cb_w3;
  uint rot_l_w1, rot_l_w3, rot_r_w2, state_bits_w3;
  uint x_is_bf16, max_count, scale_mode_w1, scale_mode_w3;
  uint meta_base_w1, meta_base_w3;
};
struct DownArgs {
  uint hidden, inter, experts, topk;
  uint rate_q4, state_bits;
  ulong per_expert_data;
  uint per_expert_scale, tier, cb, rot_l;
  uint max_count, scale_mode, meta_base, pad_meta;
};
struct TallyArgs { uint layer; uint experts; };
struct CombInvFwhtArgs { uint rows; uint hidden; uint topk; uint per_group; };
struct InvFwhtYrArgs { uint rows; uint hidden; uint pad0; uint pad1; };

inline void sioq_resolve_proj(
    const device uint* W, const device half* S,
    const device MixedExpertMeta* meta,
    uint eid, uint tier, uint meta_base,
    uint default_nw, ulong per_d, uint per_s,
    thread uint& out_nw,
    const device uint* thread & out_w,
    const device half* thread & out_s)
{
  if (tier == 14u) {
    const MixedExpertMeta m = meta[ulong(meta_base) + ulong(eid)];
    out_nw = m.rate_q4;
    out_w  = W + m.data_rel_off / 4ul;
    out_s  = S + m.scale_rel_off / 2ul;
  } else {
    out_nw = default_nw;
    out_w  = W + (ulong(eid) * per_d) / 4ul;
    out_s  = S + (ulong(eid) * ulong(per_s)) / 2ul;
  }
}

inline float sioq_trellis_scale(const device half* s_base, uint out_r, uint rows, uint tr, uint tc, uint tc_cnt, uint scale_mode) {
  if (scale_mode == 16u) {
    return float(s_base[ulong(out_r) * ulong(tc_cnt) + ulong(tc)]);
  }
  if (scale_mode == 17u) {
    const float sup = float(s_base[out_r]);
    const uint u4_bytes = (tc_cnt + 1u) >> 1u;
    const device uchar* u4_base = (const device uchar*)(s_base + rows);
    const uchar b = u4_base[ulong(out_r) * ulong(u4_bytes) + (tc >> 1u)];
    const uint q = ((tc & 1u) != 0u) ? ((uint(b) >> 4u) & 0xFu) : (uint(b) & 0xFu);
    return sup * (float(q + 1u) * (1.0f / 16.0f));
  }
  return float(s_base[ulong(tr) * ulong(tc_cnt) + ulong(tc)]);
}

inline char sioq_pop25_i8(ushort state16) {
  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return char(int(popcount(m)) - 12);
}

constant char SIOQ_CPT_LUT_I8[64] = {
  -120, -105, -95, -88, -82, -77, -72, -68,
   -64,  -60, -57, -54, -51, -48, -45, -42,
   -39,  -36, -34, -31, -29, -26, -24, -21,
   -19,  -16, -13, -11,  -8,  -6,  -3,   0,
     3,    6,   8,  11,  13,  16,  19,  21,
    24,   26,  29,  31,  34,  36,  39,  42,
    45,   48,  51,  54,  57,  60,  64,  68,
    72,   77,  82,  88,  95, 105, 120,   0
};

inline char sioq_cpt_i8(ushort state16) {
  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return SIOQ_CPT_LUT_I8[u1 + u2];
}

// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-entry E4M3 Gaussian LUT in FP16 (all 64 E4M3 entries in
constant half SIOQ_CPT_LUT_FP8_F16[64] = {
  -26.0h, -24.0h, -20.0h, -20.0h, -18.0h, -16.0h, -16.0h, -15.0h,
  -14.0h, -13.0h, -13.0h, -12.0h, -11.0h, -10.0h, -10.0h,  -9.0h,
   -9.0h,  -8.0h,  -7.5h,  -7.0h,  -6.5h,  -5.5h,  -5.0h,  -4.5h,
   -4.0h,  -3.5h,  -3.0h,  -2.5h, -1.75h, -1.25h, -0.625h, 0.0h,
  0.625h,  1.25h,  1.75h,   2.5h,   3.0h,   3.5h,   4.0h,   4.5h,
    5.0h,   5.5h,   6.5h,   7.0h,   7.5h,   8.0h,   9.0h,   9.0h,
   10.0h,  10.0h,  11.0h,  12.0h,  13.0h,  13.0h,  14.0h,  15.0h,
   16.0h,  16.0h,  18.0h,  20.0h,  20.0h,  24.0h,  26.0h,   0.0h
};

inline half sioq_cpt_fp8(ushort state16) {
  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return SIOQ_CPT_LUT_FP8_F16[u1 + u2];
}

inline void sioq_prq_decode8_i8(ushort seed, thread char out8[8]) {
  const uint base = uint(seed & 0x7FFFu);
  const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
  h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
  out8[0] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  0u) & 63u]));
  out8[1] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  6u) & 63u]));
  out8[2] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 12u) & 63u]));
  out8[3] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 18u) & 63u]));
  out8[4] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  0u) & 63u]));
  out8[5] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  6u) & 63u]));
  out8[6] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 12u) & 63u]));
  out8[7] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 18u) & 63u]));
}

template <uint RN>
inline void prq_i8_dot_tile_rn(
    const device ushort* seeds16,
    const threadgroup half (&tg_x)[8][128],
    thread float (&out)[RN])
{
  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
  for (uint g = 0u; g < 16u; ++g) {
    char w8[8];
    sioq_prq_decode8_i8(seeds16[g], w8);
    const uint k0 = g * 8u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      const float wv = float(w8[j]);
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < RN; ++r) {
        out[r] = fma(wv, float(tg_x[r][k0 + j]), out[r]);
      }
    }
  }
}

inline float ds_clip(float x, float lo, float hi) {
  return isnan(x) ? x : min(max(x, lo), hi);
}

inline float ds_swiglu_weighted(float g_raw, float u_raw, float limit, float wt) {
  const float g = ds_clip(float(bfloat(g_raw)), -INFINITY, limit);
  const float u = ds_clip(float(bfloat(u_raw)), -limit, limit);
  const float v = g * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-g)) * u * wt;
  return float(bfloat(v));
}

inline void fwht128_simd4(thread float4& v, ushort lane) {
  #pragma clang loop unroll(full)
  for (ushort d = 1; d <= 16; d <<= 1) {
    float4 o = simd_shuffle_xor(v, d);
    v = ((lane & d) == 0u) ? (v + o) : (o - v);
  }
  float a0 = v.x + v.y, b0 = v.x - v.y;
  float a1 = v.z + v.w, b1 = v.z - v.w;
  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB, uint RN>
inline void pop25_ring128_dot_fast_rn(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[8][128],
    const device half* cpt_lut12,
    ushort lane,
    thread float (&out)[RN])
{
  (void)cpt_lut12;
  uint w[NW];
  uint off = 0u;
  #pragma clang loop unroll(full)
  for (uint s = 0u; s < NW / 4u; ++s) {
    uint4 v = *(const device uint4*)(sg_ptr + off + uint(lane) * 4u);
    w[s * 4u + 0u] = v.x; w[s * 4u + 1u] = v.y;
    w[s * 4u + 2u] = v.z; w[s * 4u + 3u] = v.w;
    off += 128u;
  }
  if ((NW & 2u) != 0u) {
    uint2 v = *(const device uint2*)(sg_ptr + off + uint(lane) * 2u);
    w[(NW & ~3u) + 0u] = v.x; w[(NW & ~3u) + 1u] = v.y;
    off += 64u;
  }
  if ((NW & 1u) != 0u) {
    w[NW - 1u] = sg_ptr[off + uint(lane)];
  }
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint S_MASK = (1u << S_BITS) - 1u;
  constexpr uint SHIFT_UP = 16u - S_BITS;
  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
  #pragma clang loop unroll(full)
  for (uint g = 0u; g < 32u; ++g) {
    constexpr uint P[4] = { P0, P1, P2, P3 };
    uint base_eb = g * STEP4;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      base_eb += P[j];
      const uint bp = TOTAL_BITS - base_eb;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + S_BITS > 32u) {
        const uint wi1 = (wi + 1u < NW) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      float wv;
      if ((CB == 1u || CB == 2u) && S_BITS == 12u) {
        wv = float(cpt_lut12[val & 4095u]);
      } else {
        ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
        if (CB == 2u) {
          wv = float(sioq_cpt_fp8(st16));
        } else {
          wv = float((CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
        }
      }
      const uint idx = g * 4u + j;
      #pragma clang loop unroll(full)
      for (uint r = 0u; r < RN; ++r) {
        out[r] = fma(wv, float(tg_x[r][idx]), out[r]);
      }
    }
  }
}

inline void sioq_rate_pat(uint rq4, thread uchar pat[4]) {
  switch (rq4) {
    case  6u: pat[0]=1; pat[1]=2; pat[2]=1; pat[3]=2; break;
    case  7u: pat[0]=1; pat[1]=2; pat[2]=2; pat[3]=2; break;
    case  8u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=2; break;
    case  9u: pat[0]=2; pat[1]=2; pat[2]=2; pat[3]=3; break;
    case 10u: pat[0]=2; pat[1]=3; pat[2]=2; pat[3]=3; break;
    case 11u: pat[0]=2; pat[1]=3; pat[2]=3; pat[3]=3; break;
    case 12u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
    case 13u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=4; break;
    case 14u: pat[0]=3; pat[1]=4; pat[2]=3; pat[3]=4; break;
    case 16u: pat[0]=4; pat[1]=4; pat[2]=4; pat[3]=4; break;
    default:  pat[0]=2; pat[1]=3; pat[2]=2; pat[3]=3; break;
  }
}

template <uint RN>
inline void pop25_ring128_dot_tile_rn(
    const device uint* sg_ptr,
    const threadgroup half (&tg_x)[8][128],
    const device half* cpt_lut12,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane,
    thread float (&out)[RN],
    bool allow_lut12 = true)
{
  if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
    switch (nw) {
      case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 12u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
      default: break;
    }
  } else if (cb == 1u) {
    if (s_bits == 16u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 1u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        default: break;
      }
    }
  } else if (cb == 2u) {
    if (s_bits == 16u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 2u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        default: break;
      }
    }
  } else {
    if (s_bits == 16u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 16u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        default: break;
      }
    } else if (s_bits == 12u) {
      switch (nw) {
        case  8u: pop25_ring128_dot_fast_rn< 8u, 2u, 2u, 2u, 2u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case  9u: pop25_ring128_dot_fast_rn< 9u, 2u, 2u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 10u: pop25_ring128_dot_fast_rn<10u, 2u, 3u, 2u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 11u: pop25_ring128_dot_fast_rn<11u, 2u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 12u: pop25_ring128_dot_fast_rn<12u, 3u, 3u, 3u, 3u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 13u: pop25_ring128_dot_fast_rn<13u, 3u, 3u, 3u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 14u: pop25_ring128_dot_fast_rn<14u, 3u, 4u, 3u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        case 16u: pop25_ring128_dot_fast_rn<16u, 4u, 4u, 4u, 4u, 12u, 8u, RN>(sg_ptr, tg_x, cpt_lut12, lane, out); return;
        default: break;
      }
    }
  }
  uint w[16];
  uint w_off = 0u, in_off = 0u;
  while (w_off + 4u <= nw) {
    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    w_off += 4u; in_off += 128u;
  }
  if (w_off + 2u <= nw) {
    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w_off += 2u; in_off += 64u;
  }
  if (w_off + 1u <= nw) w[w_off] = sg_ptr[in_off + uint(lane)];
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint total_bits = nw * 32u;
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  uint end_bit = 0u;
  for (uint r = 0u; r < RN; ++r) out[r] = 0.0f;
  for (uint t = 0u; t < 128u; t += 4u) {
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
      end_bit += uint(pat[j]);
      const uint bp = total_bits - end_bit;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + s_bits > 32u) {
        uint wi1 = (wi + 1u < nw) ? (wi + 1u) : 0u;
        val |= w[wi1] << (32u - bo);
      }
      float wv;
      if ((cb == 1u || cb == 2u) && s_bits == 12u && allow_lut12) {
        wv = float(cpt_lut12[val & 4095u]);
      } else {
        ushort st16 = ushort((val & s_mask) << shift_up);
        wv = (cb == 2u) ? float(sioq_cpt_fp8(st16))
                        : float((cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16));
      }
      for (uint r = 0u; r < RN; ++r) out[r] = fma(wv, float(tg_x[r][t + j]), out[r]);
    }
  }
}
