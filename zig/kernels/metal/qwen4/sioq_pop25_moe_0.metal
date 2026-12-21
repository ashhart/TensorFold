#include <metal_stdlib>
using namespace metal;

struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
struct BucketArgs { uint slots; uint experts; uint tile_m; uint pad1; };
struct MoeTile { uint eid; uint base; uint cnt; uint pad; };
struct GuArgs {
  uint rows, hidden, inter, experts, topk;
  uint rate_q4_gate, rate_q4_up, state_bits;
  ulong per_expert_data_gate, per_expert_data_up;
  uint per_expert_scale_gate, per_expert_scale_up;
  uint tier_gate, tier_up, cb_gate, cb_up;
  uint rot_l_gate, rot_l_up, rot_r_down, state_bits_up;
  uint scale_mode_gate, scale_mode_up;
  ulong sub_off_gate, sub_off_up;
  uint per_exp_super_gate, per_exp_super_up;
  uint per_exp_sub_gate, per_exp_sub_up;
  uint row_off_gate, row_off_up;
};
struct DownArgs {
  uint rows, hidden, inter, experts, topk;
  uint rate_q4, state_bits, tier;
  ulong per_expert_data;
  uint per_expert_scale, cb;
  uint rot_l, scale_mode;
  ulong sub_off;
  uint per_exp_super, per_exp_sub;
};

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

constant char SIOQ_HSQ4_G16_TAB[256] = {
    -8,   -6,   -5,   -4,   -3,   -2,   -1,    0,    0,    1,    2,    3,    4,    5,    6,    8,
   -16,  -13,  -10,   -8,   -6,   -4,   -3,   -1,    1,    3,    4,    6,    8,   10,   13,   16,
   -23,  -19,  -15,  -12,   -9,   -6,   -4,   -1,    1,    4,    6,    9,   12,   15,   19,   23,
   -31,  -25,  -20,  -16,  -12,   -9,   -5,   -2,    2,    5,    9,   12,   16,   20,   25,   31,
   -39,  -31,  -25,  -20,  -15,  -11,   -6,   -2,    2,    6,   11,   15,   20,   25,   31,   39,
   -47,  -38,  -30,  -24,  -18,  -13,   -8,   -3,    3,    8,   13,   18,   24,   30,   38,   47,
   -54,  -44,  -35,  -28,  -21,  -15,   -9,   -3,    3,    9,   15,   21,   28,   35,   44,   54,
   -62,  -50,  -40,  -32,  -24,  -17,  -10,   -4,    4,   10,   17,   24,   32,   40,   50,   62,
   -70,  -56,  -45,  -35,  -27,  -19,  -11,   -4,    4,   11,   19,   27,   35,   45,   56,   70,
   -78,  -63,  -50,  -39,  -30,  -21,  -13,   -4,    4,   13,   21,   30,   39,   50,   63,   78,
   -85,  -69,  -55,  -43,  -33,  -23,  -14,   -5,    5,   14,   23,   33,   43,   55,   69,   85,
   -93,  -75,  -60,  -47,  -36,  -26,  -15,   -5,    5,   15,   26,   36,   47,   60,   75,   93,
  -101,  -81,  -65,  -51,  -39,  -28,  -16,   -6,    6,   16,   28,   39,   51,   65,   81,  101,
  -109,  -88,  -70,  -55,  -42,  -30,  -18,   -6,    6,   18,   30,   42,   55,   70,   88,  109,
  -116,  -94,  -75,  -59,  -45,  -32,  -19,   -7,    7,   19,   32,   45,   59,   75,   94,  116,
  -124, -100,  -80,  -63,  -48,  -34,  -20,   -7,    7,   20,   34,   48,   63,   80,  100,  124
};

inline float hi6_dot_tile(
    const device uchar* lo4_tile,
    const device uchar* hi2_tile,
    float sc_b,
    const threadgroup half* tg_x)
{
  const device uint4* lo_p = (const device uint4*)lo4_tile;
  const device uint2* hi_p = (const device uint2*)hi2_tile;
  const threadgroup half4* x4 = (const threadgroup half4*)tg_x;
  float acc = 0.0f;
  for (uint g = 0u; g < 4u; ++g) {
    const uint4 lv = lo_p[g];
    const uint2 hv = hi_p[g];
    const uint lo_a[4] = { lv.x, lv.y, lv.z, lv.w };
    const uint hi_a[2] = { hv.x, hv.y };
    for (uint j = 0u; j < 4u; ++j) {
      const uint w = lo_a[j];
      const uint h = (hi_a[j >> 1u] >> ((j & 1u) * 16u)) & 0xFFFFu;
      const float4 w0 = float4(
          float(char((((w >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u)));
      const float4 w1 = float4(
          float(char((((w >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u)));
      acc += dot(w0, float4(x4[g * 8u + j * 2u + 0u]));
      acc += dot(w1, float4(x4[g * 8u + j * 2u + 1u]));
    }
  }
  return acc * sc_b;
}

inline void hi6_dot_batch8(
    const device uchar* lo4_tile,
    const device uchar* hi2_tile,
    float sc_b,
    const threadgroup half tg_x[8][128],
    uint cnt,
    thread float out[8])
{
  for (uint m = 0u; m < cnt; ++m) out[m] = 0.0f;
  const device uint4* lo_p = (const device uint4*)lo4_tile;
  const device uint2* hi_p = (const device uint2*)hi2_tile;
  for (uint g = 0u; g < 4u; ++g) {
    const uint4 lv = lo_p[g];
    const uint2 hv = hi_p[g];
    const uint lo_a[4] = { lv.x, lv.y, lv.z, lv.w };
    const uint hi_a[2] = { hv.x, hv.y };
    for (uint j = 0u; j < 4u; ++j) {
      const uint w = lo_a[j];
      const uint h = (hi_a[j >> 1u] >> ((j & 1u) * 16u)) & 0xFFFFu;
      const float4 w0 = float4(
          float(char((((w >>  0u) & 0x0Fu) | (((h >>  0u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >>  4u) & 0x0Fu) | (((h >>  2u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >>  8u) & 0x0Fu) | (((h >>  4u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 12u) & 0x0Fu) | (((h >>  6u) & 3u) << 4u)) << 2u ^ 0x80u)));
      const float4 w1 = float4(
          float(char((((w >> 16u) & 0x0Fu) | (((h >>  8u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 20u) & 0x0Fu) | (((h >> 10u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 24u) & 0x0Fu) | (((h >> 12u) & 3u) << 4u)) << 2u ^ 0x80u)),
          float(char((((w >> 28u) & 0x0Fu) | (((h >> 14u) & 3u) << 4u)) << 2u ^ 0x80u)));
      const uint xi = g * 8u + j * 2u;
      for (uint m = 0u; m < cnt; ++m) {
        const threadgroup half4* x4 = (const threadgroup half4*)tg_x[m];
        out[m] += dot(w0, float4(x4[xi + 0u]));
        out[m] += dot(w1, float4(x4[xi + 1u]));
      }
    }
  }
  for (uint m = 0u; m < cnt; ++m) out[m] *= sc_b;
}

__attribute__((always_inline)) inline float hsq4_dot_tile(
    const device uchar* codes64,
    const device uchar* subs4,
    uint scale_mode,
    const threadgroup half* tg_x)
{
  const device uint* cw = (const device uint*)codes64;
  const uint sp_all = *(const device uint*)subs4;
  const threadgroup half4* x4 = (const threadgroup half4*)tg_x;
  float acc = 0.0f;
  if (scale_mode == 14u) {
    for (uint g = 0u; g < 16u; ++g) {
      const float mg2 = float(2 * (4 - int((sp_all >> (g * 2u)) & 3u)));
      const uint w = cw[g];
      const float4 a0 = float4(x4[g * 2u + 0u]);
      const float4 a1 = float4(x4[g * 2u + 1u]);
      const float4 w0 = float4(
          float(2 * int((w >>  0u) & 0x0Fu) - 15),
          float(2 * int((w >>  4u) & 0x0Fu) - 15),
          float(2 * int((w >>  8u) & 0x0Fu) - 15),
          float(2 * int((w >> 12u) & 0x0Fu) - 15));
      const float4 w1 = float4(
          float(2 * int((w >> 16u) & 0x0Fu) - 15),
          float(2 * int((w >> 20u) & 0x0Fu) - 15),
          float(2 * int((w >> 24u) & 0x0Fu) - 15),
          float(2 * int((w >> 28u) & 0x0Fu) - 15));
      acc = fma(dot(w0, a0) + dot(w1, a1), mg2, acc);
    }
  } else {
    for (uint g = 0u; g < 8u; ++g) {
      const uint m_off = ((sp_all >> (g * 4u)) & 0x0Fu) << 4u;
      const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
      const uint w_lo = cw[g * 2u + 0u];
      const uint w_hi = cw[g * 2u + 1u];
      const float4 f0 = float4(float(rl[(w_lo >>  0u) & 0x0Fu]), float(rl[(w_lo >>  4u) & 0x0Fu]),
                               float(rl[(w_lo >>  8u) & 0x0Fu]), float(rl[(w_lo >> 12u) & 0x0Fu]));
      const float4 f1 = float4(float(rl[(w_lo >> 16u) & 0x0Fu]), float(rl[(w_lo >> 20u) & 0x0Fu]),
                               float(rl[(w_lo >> 24u) & 0x0Fu]), float(rl[(w_lo >> 28u) & 0x0Fu]));
      const float4 f2 = float4(float(rl[(w_hi >>  0u) & 0x0Fu]), float(rl[(w_hi >>  4u) & 0x0Fu]),
                               float(rl[(w_hi >>  8u) & 0x0Fu]), float(rl[(w_hi >> 12u) & 0x0Fu]));
      const float4 f3 = float4(float(rl[(w_hi >> 16u) & 0x0Fu]), float(rl[(w_hi >> 20u) & 0x0Fu]),
                               float(rl[(w_hi >> 24u) & 0x0Fu]), float(rl[(w_hi >> 28u) & 0x0Fu]));
      acc += dot(f0, float4(x4[g * 4u + 0u])) + dot(f1, float4(x4[g * 4u + 1u]))
           + dot(f2, float4(x4[g * 4u + 2u])) + dot(f3, float4(x4[g * 4u + 3u]));
    }
  }
  return acc;
}

inline void hsq4_dot_batch8(
    const device uchar* codes64,
    const device uchar* subs4,
    uint scale_mode,
    const threadgroup half tg_x[8][128],
    uint cnt,
    thread float out_d[8])
{
  for (uint m = 0u; m < 8u; ++m) out_d[m] = 0.0f;
  if (scale_mode == 14u) {
    for (uint g = 0u; g < 16u; ++g) {
      const uchar sp = subs4[g >> 2u];
      const float mg2 = float(2 * (4 - int((sp >> ((g & 3u) * 2u)) & 3u)));
      const uint k0 = g * 8u;
      float w8[8];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 4u; ++j) {
        const uchar b = codes64[g * 4u + j];
        w8[j * 2u + 0u] = float(2 * int(b & 0x0Fu) - 15) * mg2;
        w8[j * 2u + 1u] = float(2 * int(b >> 4u)   - 15) * mg2;
      }
      for (uint m = 0u; m < cnt; ++m) {
        float a = out_d[m];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) a = fma(w8[j], float(tg_x[m][k0 + j]), a);
        out_d[m] = a;
      }
    }
  } else {
    for (uint g = 0u; g < 8u; ++g) {
      const uchar sb = subs4[g >> 1u];
      const uint m_off = uint(((g & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
      const constant char* rl = SIOQ_HSQ4_G16_TAB + m_off;
      const uint k0 = g * 16u;
      float w16[16];
      #pragma clang loop unroll(full)
      for (uint j = 0u; j < 8u; ++j) {
        const uchar b = codes64[g * 8u + j];
        w16[j * 2u + 0u] = float(rl[b & 0x0Fu]);
        w16[j * 2u + 1u] = float(rl[b >> 4u]);
      }
      for (uint m = 0u; m < cnt; ++m) {
        float a = out_d[m];
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 16u; ++j) a = fma(w16[j], float(tg_x[m][k0 + j]), a);
        out_d[m] = a;
      }
    }
  }
}

inline char sioq_cpt_i8(ushort state16) {
  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return SIOQ_CPT_LUT_I8[u1 + u2];
}

inline void sioq_prq_decode8_i8(ushort seed, thread char out8[8]) {
  const uint base = uint(seed & 0x7FFFu);
  const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
  uint h0 = base * 0x9E3779B1u + 0x85EBCA77u;
  h0 ^= h0 >> 16u;
  h0 *= 0x7FEB352Du;
  h0 ^= h0 >> 15u;
  uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu;
  h1 ^= h1 >> 15u;
  h1 *= 0x165667B1u;
  h1 ^= h1 >> 16u;
  out8[0] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  0u) & 63u]));
  out8[1] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >>  6u) & 63u]));
  out8[2] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 12u) & 63u]));
  out8[3] = char(sign * int(SIOQ_CPT_LUT_I8[(h0 >> 18u) & 63u]));
  out8[4] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  0u) & 63u]));
  out8[5] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >>  6u) & 63u]));
  out8[6] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 12u) & 63u]));
  out8[7] = char(sign * int(SIOQ_CPT_LUT_I8[(h1 >> 18u) & 63u]));
}

inline float prq_i8_dot_tile(
    const device ushort* seeds16,
    const threadgroup half* tg_x)
{
  float acc = 0.0f;
  for (uint g = 0u; g < 16u; ++g) {
    char w8[8];
    sioq_prq_decode8_i8(seeds16[g], w8);
    const uint k0 = g * 8u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 8u; ++j) {
      acc = fma(float(w8[j]), float(tg_x[k0 + j]), acc);
    }
  }
  return acc;
}

template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
inline float pop25_ring128_dot_fast(
    const device uint* sg_ptr,
    const threadgroup half* tg_x,
    ushort lane)
{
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
  float acc = 0.0f;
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
      ushort st16 = ushort((val & S_MASK) << SHIFT_UP);
      const char q = (CB == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
      acc = fma(float(q), float(tg_x[g * 4u + j]), acc);
    }
  }
  return acc;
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
    default:  pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
  }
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

inline float q4_swiglu(float g, float u) {
  const float gate = float(bfloat(g));
  const float up = float(bfloat(u));
  const float silu = gate * metal::precise::divide(1.0f, 1.0f + metal::precise::exp(-gate));
  return float(bfloat(silu * up));
}

inline float pop25_ring128_dot_tile(
    const device uint* sg_ptr,
    const threadgroup half* tg_x,
    uint nw,
    uint s_bits,
    uint cb,
    ushort lane)
{
  if (cb == 1u) {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, tg_x, lane);
        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, tg_x, lane);
        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, tg_x, lane);
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, tg_x, lane);
        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, tg_x, lane);
        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, tg_x, lane);
        default: break;
      }
    }
  } else {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, tg_x, lane);
        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, tg_x, lane);
        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, tg_x, lane);
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: return pop25_ring128_dot_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, tg_x, lane);
        case  9u: return pop25_ring128_dot_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
        case 10u: return pop25_ring128_dot_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
        case 11u: return pop25_ring128_dot_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
        case 12u: return pop25_ring128_dot_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, tg_x, lane);
        case 13u: return pop25_ring128_dot_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, tg_x, lane);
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
  if (w_off + 1u <= nw) {
    w[w_off] = sg_ptr[in_off + uint(lane)];
  }
  uchar pat[4];
  sioq_rate_pat(nw, pat);
  const uint total_bits = nw * 32u;
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  uint end_bit = 0u;
  float acc = 0.0f;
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
      ushort st16 = ushort((val & s_mask) << shift_up);
      const char q = (cb == 1u) ? sioq_cpt_i8(st16) : sioq_pop25_i8(st16);
      acc = fma(float(q), float(tg_x[t + j]), acc);
    }
  }
  return acc;
}
