// Muse Glimmer 1.5 exact GGUF Q4_K projections: one simdgroup an output, fixed lane order and an XOR butterfly.
#include "mg_common.h"
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)

inline float mg_q4k_half(device const uchar* p) {
  return float(as_type<half>(ushort(ushort(p[0]) | (ushort(p[1]) << 8))));
}

// Lane l sums element l of each 32-value group, blocks then groups ascending; RB never alters a row's sums.
template <typename OutT, int RB>
[[kernel, max_total_threads_per_threadgroup(128)]] void mg_q4k_gemv(
    device const bfloat* X [[buffer(0)]],
    device const uchar* W [[buffer(1)]],
    device OutT* Y [[buffer(2)]],
    constant DenseArgs& a [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint n = tg * 4u + sg;
  if (n >= a.N) return;
  const uint nb = a.K >> 8;
  device const uchar* wr = W + ulong(n) * ulong(nb) * 144ul;
  for (uint r0 = 0; r0 < a.rows; r0 += uint(RB)) {
    float acc[RB];
    for (int r = 0; r < RB; ++r) acc[r] = 0.0f;
    for (uint b = 0; b < nb; ++b) {
      device const uchar* blk = wr + ulong(b) * 144ul;
      const float d = mg_q4k_half(blk);
      const float dmin = mg_q4k_half(blk + 2);
      for (uint j = 0; j < 8u; ++j) {
        uint sc;
        uint m;
        if (j < 4u) {
          sc = uint(blk[4u + j]) & 63u;
          m = uint(blk[8u + j]) & 63u;
        } else {
          sc = (uint(blk[8u + j]) & 15u) | ((uint(blk[j]) >> 6) << 4);
          m = (uint(blk[8u + j]) >> 4) | ((uint(blk[4u + j]) >> 6) << 4);
        }
        const float dl = d * float(sc);
        const float ml = dmin * float(m);
        const uint byte = uint(blk[16u + 32u * (j >> 1) + lane]);
        const uint q = (j & 1u) != 0u ? (byte >> 4) : (byte & 15u);
        const float w = dl * float(q) - ml;
        const ulong col = ulong(b) * 256ul + ulong(j) * 32ul + ulong(lane);
        for (int r = 0; r < RB; ++r) {
          const uint row = min(r0 + uint(r), a.rows - 1u);
          const float xv = float(X[ulong(row) * ulong(a.x_stride) + col]);
          acc[r] = acc[r] + w * xv;
        }
      }
    }
    for (int r = 0; r < RB; ++r) {
      float v = acc[r];
      v = v + simd_shuffle_xor(v, ushort(16));
      v = v + simd_shuffle_xor(v, ushort(8));
      v = v + simd_shuffle_xor(v, ushort(4));
      v = v + simd_shuffle_xor(v, ushort(2));
      v = v + simd_shuffle_xor(v, ushort(1));
      if (lane == 0u && r0 + uint(r) < a.rows) Y[ulong(r0 + uint(r)) * ulong(a.y_stride) + n] = OutT(v);
    }
  }
}

template [[host_name("mg_q4k_gemv_bf16_r1")]] kernel void mg_q4k_gemv<bfloat, 1>(device const bfloat*, device const uchar*, device bfloat*, constant DenseArgs&, uint, uint, uint);
template [[host_name("mg_q4k_gemv_bf16_r4")]] kernel void mg_q4k_gemv<bfloat, 4>(device const bfloat*, device const uchar*, device bfloat*, constant DenseArgs&, uint, uint, uint);
template [[host_name("mg_q4k_gemv_bf16_r8")]] kernel void mg_q4k_gemv<bfloat, 8>(device const bfloat*, device const uchar*, device bfloat*, constant DenseArgs&, uint, uint, uint);
