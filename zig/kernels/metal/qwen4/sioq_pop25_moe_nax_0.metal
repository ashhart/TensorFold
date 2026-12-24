#include <metal_stdlib>
#include <metal_simdgroup>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

#define Q4_NAX_UNROLL _Pragma("clang loop unroll(full)")

struct FwhtArgs { uint rows; uint hidden; uint use_rot; uint pad0; };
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

constant int8_t NAX_CPT_LUT_I8[64] = {
  -120, -105, -95, -88, -82, -77, -72, -68,
   -64,  -60, -57, -54, -51, -48, -45, -42,
   -39,  -36, -34, -31, -29, -26, -24, -21,
   -19,  -16, -13, -11,  -8,  -6,  -3,   0,
     3,    6,   8,  11,  13,  16,  19,  21,
    24,   26,  29,  31,  34,  36,  39,  42,
    45,   48,  51,  54,  57,  60,  64,  68,
    72,   77,  82,  88,  95, 105, 120,   0
};

constant int8_t NAX_HSQ4_G16_TAB[256] = {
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

inline int8_t nax_pop25_i8(ushort state16) {
  uint m = (uint(state16) * 0xCBAC1FEDu + 0x9E3779B9u) >> 8u;
  return int8_t(int(popcount(m)) - 12);
}
inline int8_t nax_cpt_i8(ushort state16) {
  const uint u1 = (uint(state16) * 0x9E3779B1u + 0x243F6A88u) >> 27u;
  const uint u2 = (uint(state16) * 0x85EBCA77u + 0xB7E15162u) >> 27u;
  return NAX_CPT_LUT_I8[u1 + u2];
}
inline void nax_fwht128_simd4(thread float4& v, ushort lane) {
  Q4_NAX_UNROLL
  for (ushort d = 1; d <= 16; d <<= 1) {
    float4 o = simd_shuffle_xor(v, d);
    v = ((lane & d) == 0u) ? (v + o) : (o - v);
  }
  float a0 = v.x + v.y, b0 = v.x - v.y;
  float a1 = v.z + v.w, b1 = v.z - v.w;
  v = float4(a0 + a1, b0 + b1, a0 - a1, b0 - b1) * 0.08838834764831845f;
}
inline float nax_q4_swiglu(float g, float u) {
  const float gate = float(bfloat(g));
  const float up = float(bfloat(u));
  const float silu = gate * (1.0f / (1.0f + metal::exp(-gate)));
  return float(bfloat(silu * up));
}

// Unpack 128 int8 weights for one output row (lane of 32-row stripe) into tg_row[0..127]
template <uint NW, uint P0, uint P1, uint P2, uint P3, uint S_BITS, uint CB>
inline void nax_unpack_trellis_fast(const device uint* sg_ptr, threadgroup int8_t* dst, ushort lane) {
  uint w[NW];
  uint off = 0u;
  Q4_NAX_UNROLL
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
  if ((NW & 1u) != 0u) w[NW - 1u] = sg_ptr[off + uint(lane)];
  constexpr uint TOTAL_BITS = NW * 32u;
  constexpr uint STEP4 = P0 + P1 + P2 + P3;
  constexpr uint S_MASK = (1u << S_BITS) - 1u;
  constexpr uint SHIFT_UP = 16u - S_BITS;
  threadgroup char4* dst4 = (threadgroup char4*)dst;
  Q4_NAX_UNROLL
  for (uint g = 0u; g < 32u; ++g) {
    constexpr uint P[4] = { P0, P1, P2, P3 };
    uint base_eb = g * STEP4;
    int8_t q4[4];
    Q4_NAX_UNROLL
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
      q4[j] = (CB == 1u) ? nax_cpt_i8(st16) : nax_pop25_i8(st16);
    }
    dst4[g] = char4(q4[0], q4[1], q4[2], q4[3]);
  }
}

inline void nax_unpack_trellis(const device uint* sg_ptr, threadgroup int8_t* dst, uint nw, uint s_bits, uint cb, ushort lane) {
  if (cb == 1u) {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 12u, 1u>(sg_ptr, dst, lane); return;
        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 12u, 1u>(sg_ptr, dst, lane); return;
        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 12u, 1u>(sg_ptr, dst, lane); return;
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 16u, 1u>(sg_ptr, dst, lane); return;
        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 16u, 1u>(sg_ptr, dst, lane); return;
        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 16u, 1u>(sg_ptr, dst, lane); return;
        default: break;
      }
    }
  } else {
    if (s_bits == 12u) {
      switch (nw) {
        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 12u, 8u>(sg_ptr, dst, lane); return;
        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 12u, 8u>(sg_ptr, dst, lane); return;
        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 12u, 8u>(sg_ptr, dst, lane); return;
        default: break;
      }
    } else if (s_bits == 16u) {
      switch (nw) {
        case  8u: nax_unpack_trellis_fast< 8u, 2u, 2u, 2u, 2u, 16u, 8u>(sg_ptr, dst, lane); return;
        case  9u: nax_unpack_trellis_fast< 9u, 2u, 2u, 2u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
        case 10u: nax_unpack_trellis_fast<10u, 2u, 3u, 2u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
        case 11u: nax_unpack_trellis_fast<11u, 2u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
        case 12u: nax_unpack_trellis_fast<12u, 3u, 3u, 3u, 3u, 16u, 8u>(sg_ptr, dst, lane); return;
        case 13u: nax_unpack_trellis_fast<13u, 3u, 3u, 3u, 4u, 16u, 8u>(sg_ptr, dst, lane); return;
        default: break;
      }
    }
  }
  uint w[16];
  uint w_off = 0u, in_off = 0u;
  while (w_off + 4u <= nw) {
    uint4 v = *(const device uint4*)(sg_ptr + in_off + uint(lane) * 4u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y; w[w_off + 2u] = v.z; w[w_off + 3u] = v.w;
    w_off += 4u; in_off += 128u;
  }
  if (w_off + 2u <= nw) {
    uint2 v = *(const device uint2*)(sg_ptr + in_off + uint(lane) * 2u);
    w[w_off + 0u] = v.x; w[w_off + 1u] = v.y;
    w_off += 2u; in_off += 64u;
  }
  if (w_off + 1u <= nw) w[w_off] = sg_ptr[in_off + uint(lane)];
  uchar pat[4];
  switch (nw) {
    case  6u: pat[0]=1; pat[1]=2; pat[2]=1; pat[3]=2; break;
    case  7u: pat[0]=1; pat[1]=2; pat[2]=2; pat[3]=2; break;
    case 13u: pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=4; break;
    case 14u: pat[0]=3; pat[1]=4; pat[2]=3; pat[3]=4; break;
    case 16u: pat[0]=4; pat[1]=4; pat[2]=4; pat[3]=4; break;
    default:  pat[0]=3; pat[1]=3; pat[2]=3; pat[3]=3; break;
  }
  const uint total_bits = nw * 32u;
  const uint s_mask = (1u << s_bits) - 1u;
  const uint shift_up = 16u - s_bits;
  uint end_bit = 0u;
  threadgroup char4* dst4 = (threadgroup char4*)dst;
  for (uint g = 0u; g < 32u; ++g) {
    int8_t q4[4];
    Q4_NAX_UNROLL
    for (uint j = 0u; j < 4u; ++j) {
      end_bit += uint(pat[j]);
      const uint bp = total_bits - end_bit;
      const uint wi = bp >> 5u;
      const uint bo = bp & 31u;
      uint val = w[wi] >> bo;
      if (bo + s_bits > 32u) val |= w[(wi + 1u < nw) ? (wi + 1u) : 0u] << (32u - bo);
      ushort st16 = ushort((val & s_mask) << shift_up);
      q4[j] = (cb == 1u) ? nax_cpt_i8(st16) : nax_pop25_i8(st16);
    }
    dst4[g] = char4(q4[0], q4[1], q4[2], q4[3]);
  }
}

inline void nax_unpack_hsq4_coop(
    const device uchar* W_e,
    const device uchar* S_u4,
    uint r0,
    uint k_dim,
    uint tc,
    uint scale_mode,
    threadgroup int8_t* tg_w,
    ushort sg,
    ushort lane)
{
  const uint sub_r = uint(lane) >> 3u;
  const uint g = uint(lane) & 7u;
  const ulong row_bytes = ulong(k_dim >> 1u);
  const ulong sub_bytes = ulong(k_dim >> 5u);
  const ulong tc_c_off = ulong(tc) * 64ul;
  const ulong tc_s_off = ulong(tc) * 4ul;
  const uint sg_r0 = uint(sg) * 32u;
  threadgroup char4* tg_w4 = (threadgroup char4*)tg_w;
  if (scale_mode == 14u) {
    Q4_NAX_UNROLL
    for (uint rb = 0u; rb < 32u; rb += 4u) {
      const uint r_tg = sg_r0 + rb + sub_r;
      const uint out_r = r0 + r_tg;
      const device uint2* cp64 = (const device uint2*)(W_e + ulong(out_r) * row_bytes + tc_c_off);
      const uint2 w01 = cp64[g];
      const uchar sp = S_u4[ulong(out_r) * sub_bytes + tc_s_off + (g >> 1u)];
      const uint sh0 = (g & 1u) * 4u;
      const int mg0 = 2 * (4 - int((sp >> sh0) & 3u));
      const int mg1 = 2 * (4 - int((sp >> (sh0 + 2u)) & 3u));
      const uint w0 = w01.x, w1 = w01.y;
      const uint d_off = r_tg * 32u + g * 4u;
      tg_w4[d_off + 0u] = char4(
          int8_t((2 * int((w0 >>  0u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >>  4u) & 0x0Fu) - 15) * mg0),
          int8_t((2 * int((w0 >>  8u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 12u) & 0x0Fu) - 15) * mg0));
      tg_w4[d_off + 1u] = char4(
          int8_t((2 * int((w0 >> 16u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 20u) & 0x0Fu) - 15) * mg0),
          int8_t((2 * int((w0 >> 24u) & 0x0Fu) - 15) * mg0), int8_t((2 * int((w0 >> 28u) & 0x0Fu) - 15) * mg0));
      tg_w4[d_off + 2u] = char4(
          int8_t((2 * int((w1 >>  0u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >>  4u) & 0x0Fu) - 15) * mg1),
          int8_t((2 * int((w1 >>  8u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 12u) & 0x0Fu) - 15) * mg1));
      tg_w4[d_off + 3u] = char4(
          int8_t((2 * int((w1 >> 16u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 20u) & 0x0Fu) - 15) * mg1),
          int8_t((2 * int((w1 >> 24u) & 0x0Fu) - 15) * mg1), int8_t((2 * int((w1 >> 28u) & 0x0Fu) - 15) * mg1));
    }
  } else {
    Q4_NAX_UNROLL
    for (uint rb = 0u; rb < 32u; rb += 4u) {
      const uint r_tg = sg_r0 + rb + sub_r;
      const uint out_r = r0 + r_tg;
      const device uint2* cp64 = (const device uint2*)(W_e + ulong(out_r) * row_bytes + tc_c_off);
      const uint2 w01 = cp64[g];
      const uchar sb = S_u4[ulong(out_r) * sub_bytes + tc_s_off + (g >> 1u)];
      const uint m_off = uint(((g & 1u) != 0u) ? (sb >> 4u) : (sb & 0x0Fu)) << 4u;
      const constant int8_t* rl = NAX_HSQ4_G16_TAB + m_off;
      const uint w0 = w01.x, w1 = w01.y;
      const uint d_off = r_tg * 32u + g * 4u;
      tg_w4[d_off + 0u] = char4(rl[(w0 >>  0u) & 0x0Fu], rl[(w0 >>  4u) & 0x0Fu], rl[(w0 >>  8u) & 0x0Fu], rl[(w0 >> 12u) & 0x0Fu]);
      tg_w4[d_off + 1u] = char4(rl[(w0 >> 16u) & 0x0Fu], rl[(w0 >> 20u) & 0x0Fu], rl[(w0 >> 24u) & 0x0Fu], rl[(w0 >> 28u) & 0x0Fu]);
      tg_w4[d_off + 2u] = char4(rl[(w1 >>  0u) & 0x0Fu], rl[(w1 >>  4u) & 0x0Fu], rl[(w1 >>  8u) & 0x0Fu], rl[(w1 >> 12u) & 0x0Fu]);
      tg_w4[d_off + 3u] = char4(rl[(w1 >> 16u) & 0x0Fu], rl[(w1 >> 20u) & 0x0Fu], rl[(w1 >> 24u) & 0x0Fu], rl[(w1 >> 28u) & 0x0Fu]);
    }
  }
}

inline void nax_unpack_prq(const device ushort* seeds16, threadgroup int8_t* dst) {
  threadgroup char4* dst4 = (threadgroup char4*)dst;
  Q4_NAX_UNROLL
  for (uint g = 0u; g < 16u; ++g) {
    const ushort seed = seeds16[g];
    const uint base = uint(seed & 0x7FFFu);
    const int sign = ((seed & 0x8000u) != 0u) ? -1 : 1;
    uint h0 = base * 0x9E3779B1u + 0x85EBCA77u; h0 ^= h0 >> 16u; h0 *= 0x7FEB352Du; h0 ^= h0 >> 15u;
    uint h1 = base * 0xC2B2AE3Du + 0x27D4EB2Fu; h1 ^= h1 >> 15u; h1 *= 0x165667B1u; h1 ^= h1 >> 16u;
    dst4[g * 2u + 0u] = char4(int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >>  0u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >>  6u) & 63u])),
                              int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >> 12u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h0 >> 18u) & 63u])));
    dst4[g * 2u + 1u] = char4(int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >>  0u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >>  6u) & 63u])),
                              int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >> 12u) & 63u])), int8_t(sign * int(NAX_CPT_LUT_I8[(h1 >> 18u) & 63u])));
  }
}

// Single-pass D_R*FWHT-128 -> int8 X_i8[rows,hidden] + blk128 scale. Grid:(hidden/128,rows,1) TG:32
[[kernel, max_total_threads_per_threadgroup(32)]] void q4_sioq_fwht_quant_a8(
    const device bfloat* X       [[buffer(0)]],
    const device float*  signsR  [[buffer(1)]],
    device int8_t*       X_i8    [[buffer(2)]],
    device float*        X_sc    [[buffer(3)]],
    constant FwhtArgs&   a       [[buffer(4)]],
    uint2 gid                    [[threadgroup_position_in_grid]],
    ushort lane                  [[thread_index_in_simdgroup]])
{
  const uint blk = gid.x, row = gid.y;
  const uint c0 = blk * 128u;
  const device bfloat* src = X + ulong(row) * ulong(a.hidden) + c0;
  float4 v;
  if (a.use_rot != 0u) {
    const device float* sr = signsR + c0;
    v = float4(float(src[lane + 0u]) * sr[lane + 0u], float(src[lane + 32u]) * sr[lane + 32u],
               float(src[lane + 64u]) * sr[lane + 64u], float(src[lane + 96u]) * sr[lane + 96u]);
    nax_fwht128_simd4(v, lane);
  } else {
    v = float4(float(src[lane + 0u]), float(src[lane + 32u]), float(src[lane + 64u]), float(src[lane + 96u]));
  }
  const float lmax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)), metal::max(metal::fabs(v.z), metal::fabs(v.w)));
  const float amax = simd_max(lmax);
  const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
  const float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
  if (lane == 0u) X_sc[ulong(row) * ulong(a.hidden >> 7u) + blk] = sc;
  device int8_t* dst = X_i8 + ulong(row) * ulong(a.hidden) + c0;
  dst[lane +  0u] = int8_t(metal::clamp(metal::rint(v.x * inv), -127.0f, 127.0f));
  dst[lane + 32u] = int8_t(metal::clamp(metal::rint(v.y * inv), -127.0f, 127.0f));
  dst[lane + 64u] = int8_t(metal::clamp(metal::rint(v.z * inv), -127.0f, 127.0f));
  dst[lane + 96u] = int8_t(metal::clamp(metal::rint(v.w * inv), -127.0f, 127.0f));
}

// Metal 4.1 Direct-NAX Grouped Gate+Up+SwiGLU+A8Quant (M_tile=16, N_tile=128, 4 SGs x matmul2d(16,32,128))
inline void nax_unpack_hi6(
    const device uchar* row_p,
    uint k_dim,
    uint tc,
    threadgroup int8_t* dst)
{
  const size_t lo_bytes = size_t(k_dim >> 1u);
  threadgroup uint* dst32 = (threadgroup uint*)dst;
  Q4_NAX_UNROLL
  for (uint q = 0u; q < 4u; ++q) {
    const uint kk = (tc << 7u) + q * 32u;
    const uint4 lo_v = *(const device uint4*)(row_p + (kk >> 1u));
    const uint2 hi_v = *(const device uint2*)(row_p + lo_bytes + (kk >> 2u));
    const uint lo_a[4] = { lo_v.x, lo_v.y, lo_v.z, lo_v.w };
    const uint hi_a[2] = { hi_v.x, hi_v.y };
    Q4_NAX_UNROLL
    for (uint g = 0u; g < 4u; ++g) {
      const uint lv = lo_a[g];
      const uint hv = (hi_a[g >> 1u] >> ((g & 1u) * 16u)) & 0xFFFFu;
      const uint b0 = lv & 0xFFu, b1 = (lv >> 8u) & 0xFFu, b2 = (lv >> 16u) & 0xFFu, b3 = lv >> 24u;
      const uint h0 = hv & 0xFFu, h1 = hv >> 8u;
      const uint p0 = (b0 & 0xFu) | (((h0 >> 0u) & 3u) << 4u)
                    | (((b0 >> 4u) | (((h0 >> 2u) & 3u) << 4u)) << 8u)
                    | (((b1 & 0xFu) | (((h0 >> 4u) & 3u) << 4u)) << 16u)
                    | (((b1 >> 4u) | (((h0 >> 6u) & 3u) << 4u)) << 24u);
      const uint p1 = (b2 & 0xFu) | (((h1 >> 0u) & 3u) << 4u)
                    | (((b2 >> 4u) | (((h1 >> 2u) & 3u) << 4u)) << 8u)
                    | (((b3 & 0xFu) | (((h1 >> 4u) & 3u) << 4u)) << 16u)
                    | (((b3 >> 4u) | (((h1 >> 6u) & 3u) << 4u)) << 24u);
      dst32[q * 8u + g * 2u + 0u] = ((p0 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
      dst32[q * 8u + g * 2u + 1u] = ((p1 << 2u) & 0xFCFCFCFCu) ^ 0x80808080u;
    }
  }
}

// Supports POP25, CPT-I8, HSQ4-Unif-G8, HSQ4-Gauss-G16, PRQ-I8, HI6. Grid: (inter/128, max_tiles, 1), TG: (128, 1, 1)
[[kernel, max_total_threads_per_threadgroup(128)]] void q4_sioq_moe_gu_nax16(
    const device uint*    W_gate     [[buffer(0)]],
    const device half*    S_gate     [[buffer(1)]],
    const device uint*    W_up       [[buffer(2)]],
    const device half*    S_up       [[buffer(3)]],
    const device int8_t*  X_i8       [[buffer(4)]],
    const device float*   X_sc       [[buffer(5)]],
    const device uint*    slot_order [[buffer(6)]],
    const device MoeTile* tiles      [[buffer(7)]],
    const device uint*    tile_total [[buffer(8)]],
    const device float*   signs_lg   [[buffer(9)]],
    const device float*   signs_lu   [[buffer(10)]],
    const device float*   signs_rd   [[buffer(11)]],
    device int8_t*        act_i8     [[buffer(12)]],
    device float*         act_sc     [[buffer(13)]],
    constant GuArgs&      a          [[buffer(14)]],
    uint2                 gid        [[threadgroup_position_in_grid]],
    ushort                sg         [[simdgroup_index_in_threadgroup]],
    ushort                lane       [[thread_index_in_simdgroup]])
{
  if (gid.y >= tile_total[0]) return;
  const MoeTile tile = tiles[gid.y];
  const uint eid = tile.eid;
  const uint cnt = tile.cnt;
  const uint tr  = gid.x;
  const uint tc_cnt = a.hidden >> 7u;
  const uint nwg = a.rate_q4_gate;
  const uint nwu = a.rate_q4_up;
  const ulong sg_words_g = ulong(nwg) * 32ul;
  const ulong sg_words_u = ulong(nwu) * 32ul;
  const device uint* wg_e = W_gate + (ulong(eid) * a.per_expert_data_gate) / 4ul
      + ((a.tier_gate == 18u) ? (ulong(a.row_off_gate) * ulong(a.hidden >> 3u))
         : (a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
  const device uint* wu_e = W_up   + (ulong(eid) * a.per_expert_data_up) / 4ul
      + ((a.tier_up == 18u) ? (ulong(a.row_off_up) * ulong(a.hidden >> 3u))
         : (a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong((a.hidden >> 4u) * 3u)) : 0ul);
  const device half* sg_base = (const device half*)(((const device uchar*)S_gate) + ulong(eid) * ulong(a.per_exp_super_gate))
      + ((a.tier_gate == 23u) ? (ulong(a.row_off_gate) * ulong(tc_cnt)) : ulong(a.row_off_gate));
  const device half* su_base = (const device half*)(((const device uchar*)S_up)   + ulong(eid) * ulong(a.per_exp_super_up))
      + ((a.tier_up == 23u) ? (ulong(a.row_off_up) * ulong(tc_cnt)) : ulong(a.row_off_up));
  const device half* sg_e = sg_base + ulong(tr) * ulong(tc_cnt);
  const device half* su_e = su_base + ulong(tr) * ulong(tc_cnt);
  const device uchar* sg_u4 = ((const device uchar*)S_gate) + a.sub_off_gate + ulong(eid) * ulong(a.per_exp_sub_gate)
      + ulong(a.row_off_gate) * ulong((a.tier_gate == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
  const device uchar* su_u4 = ((const device uchar*)S_up)   + a.sub_off_up + ulong(eid) * ulong(a.per_exp_sub_up)
      + ulong(a.row_off_up) * ulong((a.tier_up == 18u) ? (a.hidden >> 5u) : ((tc_cnt + 1u) >> 1u));
  const uint sub_rb = (tc_cnt + 1u) >> 1u;

  const uint r_loc = uint(sg) * 32u + uint(lane);
  const uint out_r = tr * 128u + r_loc;
  const uint sg_row = tr * 4u + uint(sg);
  const ulong prq_row_seeds = ulong(a.hidden >> 3u);

  threadgroup int8_t tg_a[16 * 128];
  threadgroup float  tg_as[16];
  threadgroup int8_t tg_w[128 * 128];
  threadgroup float  tg_g[4][128];
  threadgroup float  tg_u[4][128];
  threadgroup uint   tg_slots[16];
  threadgroup uint   tg_rows[16];
  if (r_loc < 16u) {
    const uint s = (r_loc < cnt) ? slot_order[tile.base + r_loc] : slot_order[tile.base];
    tg_slots[r_loc] = s;
    tg_rows[r_loc]  = s / a.topk;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  constexpr auto shape_mul = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<shape_mul, execution_simdgroup> op_mul;
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> a_ten(tg_a, dextents<int32_t, 2>(128, 16));
  tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> b_ten(tg_w, dextents<int32_t, 2>(128, 128));
  auto a_sl = a_ten.template slice<128, 16>(0, 0);
  auto b_sl = b_ten.template slice<128, 32>(0, int32_t(uint(sg) * 32u));
  auto blk_acc = op_mul.template get_destination_cooperative_tensor<
      metal::remove_addrspace_t<decltype(a_sl)>, metal::remove_addrspace_t<decltype(b_sl)>, int32_t>();
  const uint cap = blk_acc.get_capacity();
  float f_acc_g[16], f_acc_u[16];
  ushort cc_loc[16], rr_loc[16];
  Q4_NAX_UNROLL
  for (uint e = 0u; e < 16u; ++e) {
    f_acc_g[e] = 0.0f; f_acc_u[e] = 0.0f;
    if (e < cap) {
      const auto idx = blk_acc.get_multidimensional_index(e);
      cc_loc[e] = ushort(idx[0]);
      rr_loc[e] = ushort(idx[1]);
    } else { cc_loc[e] = 0u; rr_loc[e] = 0u; }
  }
