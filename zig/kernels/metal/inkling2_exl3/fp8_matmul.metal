// Exact native 128x128 OCP E4M3FN Block-FP8 dense & unembed kernels (Metal 3, 0-ULP row-invariant).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)
using namespace metal;

struct InkFp8MatmulArgs {
  uint rows, n, k, kb;
  uint row_block, scale_dtype, x_stride, y_stride;
};

struct InkFp8LogitsArgs {
  uint rows, vocab, k, kb;
  uint row_block, scale_dtype, part_stride, flags;
  float softcap;
  uint pad;
};

// Exact OCP E4M3FN byte -> float (matching core/quant/fp8.zig); every finite value is exact in bfloat.
inline float ink_fp8_e4m3(uint code) {
  const uint mag = code & 0x7Fu;
  const float v = float(as_type<half>(ushort(mag << 7))) * 256.0f;
  const float s = (code & 0x80u) != 0u ? -v : v;
  return mag == 0x7Fu ? NAN : s;
}

inline float ink_fp8_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}

inline float ink_fp8_cap(float x, float c) {
  return c * precise::tanh(precise::divide(x, c));
}

inline bool ink_fp8_argmax_better(float a, uint ia, float b, uint ib) {
  if (ia == 0xffffffffu) return false;
  if (ib == 0xffffffffu) return true;
  const bool na = isnan(a), nb = isnan(b);
  if (na || nb) {
    if (na && ia == 0u) return !(nb && ib == 0u);
    if (nb && ib == 0u) return false;
    if (na != nb) return !na;
    return ia < ib;
  }
  return a > b || (a == b && ia < ib);
}

inline void ink_fp8_decode4(const device uchar* w, ulong off, threadgroup bfloat* dst) {
  const uint q = *reinterpret_cast<const device uint*>(w + off);
  dst[0] = bfloat(ink_fp8_e4m3(q & 0xFFu));
  dst[1] = bfloat(ink_fp8_e4m3((q >> 8u) & 0xFFu));
  dst[2] = bfloat(ink_fp8_e4m3((q >> 16u) & 0xFFu));
  dst[3] = bfloat(ink_fp8_e4m3((q >> 24u) & 0xFFu));
}

// 128 thr (4 SGs), 8 rows x 32 cols/TG, 4,736 B TG: decode/verify exact 8x8 MMA + 128-K scale fold.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_m3_r8(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[8 * 136];
  threadgroup bfloat ws[4 * 8 * 24];
  threadgroup float pf[4 * 64];
  const uint row0 = tg.y * 8u;
  const uint o_sg = tg.x * 32u + sg * 8u;
  const uint r = lane >> 3;
  const uint c = lane & 7u;
  const uint ro = lane >> 2;
  const uint ko = (lane & 3u) * 4u;
  threadgroup bfloat* w8 = ws + sg * (8u * 24u);
  threadgroup float* p_sg = pf + sg * 64u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < 8u * 128u; i += 128u) {
      const uint rr = i >> 7;
      const uint cc = i & 127u;
      xs[rr * 136u + cc] = (row0 + rr < a.rows) ? X[ulong(row0 + rr) * a.x_stride + k_base + cc] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> part(0.0f);
    for (uint kk = 0u; kk < 8u; ++kk) {
      threadgroup bfloat* wd = w8 + ro * 24u + ko;
      if (o_sg + ro < a.n) {
        ink_fp8_decode4(W, ulong(o_sg + ro) * a.k + k_base + kk * 16u + ko, wd);
      } else {
        wd[0] = bfloat(0.0f); wd[1] = bfloat(0.0f); wd[2] = bfloat(0.0f); wd[3] = bfloat(0.0f);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk2 = 0u; kk2 < 2u; ++kk2) {
        simdgroup_matrix<bfloat, 8, 8> am, bm;
        simdgroup_load(am, xs + kk * 16u + kk2 * 8u, 136u);
        simdgroup_load(bm, w8 + kk2 * 8u, 24u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(part, am, bm, part);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(part, p_sg, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = (o_sg + c < a.n) ? ink_fp8_scale(S, a.scale_dtype, ulong((o_sg + c) / a.row_block) * a.kb + cb) : 0.0f;
    acc0 = fma(sc, p_sg[r * 8u + c], acc0);
    acc1 = fma(sc, p_sg[(r + 4u) * 8u + c], acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (o_sg + c < a.n) {
    if (row0 + r < a.rows) Y[ulong(row0 + r) * a.y_stride + o_sg + c] = bfloat(acc0);
    if (row0 + r + 4u < a.rows) Y[ulong(row0 + r + 4u) * a.y_stride + o_sg + c] = bfloat(acc1);
  }
}

// 128 thr (4 SGs, 2x2), 32 rows x 32 cols/TG, 11,264 B TG: prefill 0-ULP bit-identical to m3_r8.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_gemm_m3_r32(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device bfloat* Y [[buffer(3)]],
    constant InkFp8MatmulArgs& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[32 * 136];
  threadgroup bfloat ws[32 * 24];
  threadgroup float pf[4 * 64];
  const uint row0 = tg.y * 32u;
  const uint o0 = tg.x * 32u;
  const uint sg_r = sg >> 1;
  const uint sg_c = sg & 1u;
  const uint r = lane >> 3;
  const uint c = lane & 7u;
  const uint ro = tid >> 2;
  const uint ko = (tid & 3u) * 4u;
  threadgroup float* p_sg = pf + sg * 64u;
  float acc[2][2][2] = {{{0.0f, 0.0f}, {0.0f, 0.0f}}, {{0.0f, 0.0f}, {0.0f, 0.0f}}};
  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < 32u * 128u; i += 128u) {
      const uint rr = i >> 7;
      const uint cc = i & 127u;
      xs[rr * 136u + cc] = (row0 + rr < a.rows) ? X[ulong(row0 + rr) * a.x_stride + k_base + cc] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> part[2][2];
    for (uint rt = 0u; rt < 2u; ++rt)
      for (uint ct = 0u; ct < 2u; ++ct) part[rt][ct] = simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0u; kk < 8u; ++kk) {
      threadgroup bfloat* wd = ws + ro * 24u + ko;
      if (o0 + ro < a.n) {
        ink_fp8_decode4(W, ulong(o0 + ro) * a.k + k_base + kk * 16u + ko, wd);
      } else {
        wd[0] = bfloat(0.0f); wd[1] = bfloat(0.0f); wd[2] = bfloat(0.0f); wd[3] = bfloat(0.0f);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk2 = 0u; kk2 < 2u; ++kk2) {
        simdgroup_matrix<bfloat, 8, 8> am[2], bm[2];
        for (uint rt = 0u; rt < 2u; ++rt)
          simdgroup_load(am[rt], xs + (sg_r * 16u + rt * 8u) * 136u + kk * 16u + kk2 * 8u, 136u);
        for (uint ct = 0u; ct < 2u; ++ct)
          simdgroup_load(bm[ct], ws + (sg_c * 16u + ct * 8u) * 24u + kk2 * 8u, 24u, ulong2(0, 0), true);
        for (uint rt = 0u; rt < 2u; ++rt)
          for (uint ct = 0u; ct < 2u; ++ct) simdgroup_multiply_accumulate(part[rt][ct], am[rt], bm[ct], part[rt][ct]);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint rt = 0u; rt < 2u; ++rt) {
      for (uint ct = 0u; ct < 2u; ++ct) {
        const uint oc = o0 + sg_c * 16u + ct * 8u + c;
        const float sc = (oc < a.n) ? ink_fp8_scale(S, a.scale_dtype, ulong(oc / a.row_block) * a.kb + cb) : 0.0f;
        simdgroup_store(part[rt][ct], p_sg, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        acc[rt][ct][0] = fma(sc, p_sg[r * 8u + c], acc[rt][ct][0]);
        acc[rt][ct][1] = fma(sc, p_sg[(r + 4u) * 8u + c], acc[rt][ct][1]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (uint rt = 0u; rt < 2u; ++rt) {
    const uint r_base = row0 + sg_r * 16u + rt * 8u;
    for (uint ct = 0u; ct < 2u; ++ct) {
      const uint oc = o0 + sg_c * 16u + ct * 8u + c;
      if (oc >= a.n) continue;
      if (r_base + r < a.rows) Y[ulong(r_base + r) * a.y_stride + oc] = bfloat(acc[rt][ct][0]);
      if (r_base + r + 4u < a.rows) Y[ulong(r_base + r + 4u) * a.y_stride + oc] = bfloat(acc[rt][ct][1]);
    }
  }
}

// 128 thr (4 SGs), 8 rows x 32 vocab cols/TG, 5,760 B TG: raw BF16 or softcap30 (A9a) + argmax partials.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_ink2_fp8_logits_m3(
    const device bfloat* X [[buffer(0)]], const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]], device float* logits_out [[buffer(3)]],
    device float* part_vals [[buffer(4)]], device uint* part_ids [[buffer(5)]],
    device bfloat* raw_out [[buffer(6)]], constant InkFp8LogitsArgs& a [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat xs[8 * 136];
  threadgroup bfloat ws[4 * 8 * 24];
  threadgroup float pf[4 * 64];
  threadgroup float out_tg[8 * 32];
  const uint row0 = tg.y * 8u;
  const uint o0 = tg.x * 32u;
  const uint o_sg = o0 + sg * 8u;
  const uint r = lane >> 3;
  const uint c = lane & 7u;
  const uint ro = lane >> 2;
  const uint ko = (lane & 3u) * 4u;
  threadgroup bfloat* w8 = ws + sg * (8u * 24u);
  threadgroup float* p_sg = pf + sg * 64u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;
  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < 8u * 128u; i += 128u) {
      const uint rr = i >> 7;
      const uint cc = i & 127u;
      xs[rr * 136u + cc] = (row0 + rr < a.rows) ? X[ulong(row0 + rr) * a.k + k_base + cc] : bfloat(0.0f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_matrix<float, 8, 8> part(0.0f);
    for (uint kk = 0u; kk < 8u; ++kk) {
      threadgroup bfloat* wd = w8 + ro * 24u + ko;
      if (o_sg + ro < a.vocab) {
        ink_fp8_decode4(W, ulong(o_sg + ro) * a.k + k_base + kk * 16u + ko, wd);
      } else {
        wd[0] = bfloat(0.0f); wd[1] = bfloat(0.0f); wd[2] = bfloat(0.0f); wd[3] = bfloat(0.0f);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
      for (uint kk2 = 0u; kk2 < 2u; ++kk2) {
        simdgroup_matrix<bfloat, 8, 8> am, bm;
        simdgroup_load(am, xs + kk * 16u + kk2 * 8u, 136u);
        simdgroup_load(bm, w8 + kk2 * 8u, 24u, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(part, am, bm, part);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    simdgroup_store(part, p_sg, 8u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const float sc = (o_sg + c < a.vocab) ? ink_fp8_scale(S, a.scale_dtype, ulong((o_sg + c) / a.row_block) * a.kb + cb) : 0.0f;
    acc0 = fma(sc, p_sg[r * 8u + c], acc0);
    acc1 = fma(sc, p_sg[(r + 4u) * 8u + c], acc1);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if ((a.flags & 4u) != 0u) {
    if (o_sg + c < a.vocab) {
      if (row0 + r < a.rows) raw_out[ulong(row0 + r) * a.vocab + o_sg + c] = bfloat(acc0);
      if (row0 + r + 4u < a.rows) raw_out[ulong(row0 + r + 4u) * a.vocab + o_sg + c] = bfloat(acc1);
    }
    return;
  }
  out_tg[r * 32u + sg * 8u + c] = acc0;
  out_tg[(r + 4u) * 32u + sg * 8u + c] = acc1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint dr = 0u; dr < 2u; ++dr) {
    const uint rr = sg * 2u + dr;
    const uint row = row0 + rr;
    if (row >= a.rows) continue;
    const uint col = o0 + lane;
    float v = 0.0f;
    uint id = 0xffffffffu;
    if (col < a.vocab) {
      // A9(a): unembed rounds to bf16 before widening for softcap30.
      v = ink_fp8_cap(float(bfloat(out_tg[rr * 32u + lane])), a.softcap);
      id = col;
      if ((a.flags & 1u) != 0u) logits_out[ulong(row) * a.vocab + col] = v;
    }
    if ((a.flags & 2u) != 0u) {
      for (ushort d = 16u; d > 0u; d >>= 1u) {
        const float ov = simd_shuffle_xor(v, d);
        const uint oid = simd_shuffle_xor(id, d);
        if (ink_fp8_argmax_better(ov, oid, v, id)) { v = ov; id = oid; }
      }
      if (lane == 0u) {
        const ulong idx = ulong(row) * a.part_stride + tg.x;
        part_vals[idx] = v;
        part_ids[idx] = id;
      }
    }
  }
}
