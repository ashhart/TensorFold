// Shared Core LBF11: 100% bit-exact lossless 11.2-bit BF16 compression (zero bits lost, memcmp == 0).
#include <metal_stdlib>
using namespace metal;

constant constexpr ulong TF_LBF11_WAVE_BYTES = 352ul;

struct TfLbf11Meta {
  uint e_base;
  uint base_pair;
  uint total_esc;
  uint n_waves;
};

struct TfLbf11Args {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  uint col_off;
  uint act_mode;
  uint streams;
  uint e_base;
  uint base_pair;
  uint flags;
  uint pad0;
};

struct TfLbf11DualArgs {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  uint e_base_g;
  uint base_pair_g;
  uint e_base_u;
  uint base_pair_u;
  uint pad0;
};

inline float4 tf_lbf11_bf16x4(uint2 u) {
  return float4(as_type<bfloat4>(u));
}

inline bfloat tf_lbf11_post_bf16(float x, uint act_mode, uint streams) {
  if (act_mode == 0u) return bfloat(x);
  const float divided = float(bfloat(float(bfloat(x)) / float(streams)));
  const float e = metal::precise::exp(-metal::abs(divided));
  if (act_mode == 2u) {
    const float sig = float(bfloat((divided < 0.0f ? e : 1.0f) / (1.0f + e)));
    return bfloat(2.0f * sig);
  }
  const float silu = (divided < 0.0f ? divided * e : divided) / (1.0f + e);
  return bfloat(silu);
}

// 32-lane zero-LUT bit-exact BF16 unpack returning 8 contiguous bfloats as uint4 (memcmp == 0).
inline uint4 tf_lbf11_unpack8(
    uint2 sm2, uint bits24, device const uchar* esc, thread uint& esc_cur, uint base_pair) {
  const uint m7 = bits24 & (bits24 >> 1) & (bits24 >> 2) & 0x00249249u;
  const uint my_esc = popcount(m7);
  const uint pfx = simd_prefix_exclusive_sum(my_esc);
  uint le = esc_cur + pfx;
  esc_cur += simd_broadcast(pfx + my_esc, 31u);

  const uint e01 = base_pair + ((bits24 & 0x000007u) << 7) + ((bits24 & 0x000038u) << 20);
  const uint e23 = base_pair + ((bits24 & 0x0001C0u) << 1) + ((bits24 & 0x000E00u) << 14);
  const uint e45 = base_pair + ((bits24 & 0x007000u) >> 5) + ((bits24 & 0x038000u) <<  8);
  const uint e67 = base_pair + ((bits24 & 0x1C0000u) >> 11) + ((bits24 & 0xE00000u) <<  2);

  uint b01 = ((sm2.x & 0x00800080u) << 8) | (sm2.x & 0x007F007Fu) | e01;
  uint b23 = (sm2.x & 0x80008000u) | ((sm2.x >> 8) & 0x007F007Fu) | e23;
  uint b45 = ((sm2.y & 0x00800080u) << 8) | (sm2.y & 0x007F007Fu) | e45;
  uint b67 = (sm2.y & 0x80008000u) | ((sm2.y >> 8) & 0x007F007Fu) | e67;

  if (m7 != 0u) {
    if ((m7 & 0x000001u) != 0u) b01 = (b01 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000008u) != 0u) b01 = (b01 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x000040u) != 0u) b23 = (b23 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x000200u) != 0u) b23 = (b23 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x001000u) != 0u) b45 = (b45 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x008000u) != 0u) b45 = (b45 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
    if ((m7 & 0x040000u) != 0u) b67 = (b67 & 0xFFFF807Fu) | (uint(esc[le++]) << 7);
    if ((m7 & 0x200000u) != 0u) b67 = (b67 & 0x807FFFFFu) | (uint(esc[le++]) << 23);
  }
  return uint4(b01, b23, b45, b67);
}
