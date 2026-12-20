// Chunked GPU EXL3 -> BF16 row-slice dequantization (all codebooks, 1..8 bpw incl. half-bits, suh/svh & su/sv).
#include <metal_stdlib>
#pragma METAL fp contract(off)
using namespace metal;

struct TfExl3DequantArgs {
  uint k, n, halves, codebook;
  uint su_signs, sv_signs, row_start, row_count;
  ulong out_stride, tile_k_stride, tile_n_stride;
};

inline float tf_exl3_dq_scale(const device ushort* p, uint i, uint signs) {
  if (signs) return ((p[i >> 4] >> (i & 15u)) & 1u) ? -1.0f : 1.0f;
  return float(as_type<half>(p[i]));
}

inline uint tf_exl3_dq_word(const device ushort* tile, uint i) {
  return uint(tile[2u * i]) | (uint(tile[2u * i + 1u]) << 16);
}

inline ushort tf_exl3_dq_mapped_state(const device ushort* tile, uint map) {
  const uint wi = map & 63u, off = (map >> 6) & 31u;
  const uint lo = tf_exl3_dq_word(tile, wi);
  const uint hi = tf_exl3_dq_word(tile, map >> 11);
  const uint carry = (hi >> ((32u - off) & 31u)) & (0u - uint(off != 0u));
  return ushort(((lo << off) | carry) >> 16);
}

inline half tf_exl3_dq_value(ushort state, uint codebook) {
  uint x = uint(state) * (codebook == 2u ? 0x83DCD12Du : codebook == 1u ? 0xCBAC1FEDu : 89226354u);
  if (codebook == 2u) {
    const uint h = 1024u + (x & 255u) + ((x >> 8) & 255u) + ((x >> 16) & 255u) + (x >> 24);
    return half(fma(float(h), float(as_type<half>(ushort(0x1EEE))), float(as_type<half>(ushort(0xC931)))));
  }
  if (codebook == 0u) x += 64248484u;
  x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
  return half(float(as_type<half>(ushort(x))) + float(as_type<half>(ushort(x >> 16))));
}

inline void tf_exl3_dq_hadamard(thread float (&v)[4], uint lane) {
  for (uint d = 1u; d < 32u; d *= 2u) {
    for (uint j = 0u; j < 4u; ++j) {
      const float peer = simd_shuffle_xor(v[j], ushort(d));
      v[j] = (lane & d) ? peer - v[j] : v[j] + peer;
    }
  }
  const float a = v[0], b = v[1], c = v[2], d = v[3];
  v[0] = a + b; v[1] = a - b; v[2] = c + d; v[3] = c - d;
  const float e = v[0], f = v[1], g = v[2], h = v[3];
  v[0] = e + g; v[1] = f + h; v[2] = e - g; v[3] = f - h;
}

// Dequantizes output rows [row_start .. row_start + row_count) of W[K, N] into row-major BF16 out[row_count, K].
[[kernel, max_total_threads_per_threadgroup(128)]]
void tf_exl3_dequant_rows_bf16(
    const device uchar* trellis [[buffer(0)]],
    const device ushort* su [[buffer(1)]],
    const device ushort* sv [[buffer(2)]],
    device bfloat* out [[buffer(3)]],
    constant TfExl3DequantArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint kb = tg.x;
  const uint nb = (a.row_start >> 7) + tg.y;
  if (kb >= (a.k >> 7) || nb >= (a.n >> 7)) return;
  const uint k0 = kb << 7, n0 = nb << 7;
  const uint r_tile = lane & 15u, ring = 128u * a.halves;
  uint maps[4];
  for (uint ci = 0u; ci < 4u; ++ci) {
    const uint col = sg + ci * 4u;
    const uint p = 8u * (4u * (col & 7u) + ((r_tile & 7u) >> 1)) + 4u * (col >> 3) + 2u * (r_tile >> 3) + (r_tile & 1u);
    const uint end = ((p + 1u) * a.halves - ((a.halves & 1u) ? ((p + 1u) & 1u) : 0u)) >> 1;
    const uint start = (end + ring - 16u) % ring;
    const uint wi = start >> 5, off = start & 31u;
    const uint next = (wi + 1u == 4u * a.halves) ? 0u : (wi + 1u);
    maps[ci] = wi | (off << 6) | (next << 11);
  }
  threadgroup float buf[32][129];
  const uint tk_base = kb * 8u + (lane >> 4);
  for (uint p = 0u; p < 4u; ++p) {
    const float su_val = tf_exl3_dq_scale(su, k0 + p * 32u + lane, a.su_signs);
    for (uint iter = 0u; iter < 32u; ++iter) {
      const uint c = iter * 4u + sg;
      const uint tn = nb * 8u + (c >> 4);
      const uint map = maps[iter & 3u];
      const device uchar* col_base = trellis + ulong(tn) * a.tile_n_stride;
      float v[4];
      for (uint j = 0u; j < 4u; ++j) {
        const device ushort* tile = reinterpret_cast<const device ushort*>(
            col_base + ulong(tk_base + 2u * j) * a.tile_k_stride);
        v[j] = float(tf_exl3_dq_value(tf_exl3_dq_mapped_state(tile, map), a.codebook));
      }
      tf_exl3_dq_hadamard(v, lane);
      buf[lane][c] = (v[p] * 0.08838834764831845f) * su_val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < 32u; r += 4u) {
      const uint k = k0 + p * 32u + r;
      float u[4];
      for (uint j = 0u; j < 4u; ++j) u[j] = buf[r][lane + 32u * j];
      tf_exl3_dq_hadamard(u, lane);
      for (uint j = 0u; j < 4u; ++j) {
        const uint n = n0 + lane + 32u * j;
        if (n >= a.row_start && n < a.row_start + a.row_count) {
          const float sv_val = tf_exl3_dq_scale(sv, n, a.sv_signs);
          out[ulong(n - a.row_start) * a.out_stride + k] = bfloat((u[j] * 0.08838834764831845f) * sv_val);
        }
      }
    }
    if (p < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
