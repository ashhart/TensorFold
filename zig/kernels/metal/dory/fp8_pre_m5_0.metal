// Dory 1.0 128x128 OCP E4M3FN Block-FP8 LM head Metal 3 kernels (0-ULP row-invariant + fused argmax, <= 8 KB TG).
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
#pragma METAL fp contract(off)

using namespace metal;

struct DoryFp8M3Args {
  uint rows, n, k, kb;
  uint row_block, scale_dtype, x_stride, y_stride;
};

struct DoryFp8ArgmaxPair {
  float val;
  uint idx;
};

struct DoryFp8ReduceArgs {
  uint rows, count;
};

// Exact 256-entry OCP E4M3FN byte -> IEEE FP16 raw bits table (512 B, L1-resident, 100% bit-exact).
constant ushort k_dory_fp8_f16[256] = {
  0x0000u, 0x1800u, 0x1C00u, 0x1E00u, 0x2000u, 0x2100u, 0x2200u, 0x2300u, 0x2400u, 0x2480u, 0x2500u, 0x2580u, 0x2600u, 0x2680u, 0x2700u, 0x2780u,
  0x2800u, 0x2880u, 0x2900u, 0x2980u, 0x2A00u, 0x2A80u, 0x2B00u, 0x2B80u, 0x2C00u, 0x2C80u, 0x2D00u, 0x2D80u, 0x2E00u, 0x2E80u, 0x2F00u, 0x2F80u,
  0x3000u, 0x3080u, 0x3100u, 0x3180u, 0x3200u, 0x3280u, 0x3300u, 0x3380u, 0x3400u, 0x3480u, 0x3500u, 0x3580u, 0x3600u, 0x3680u, 0x3700u, 0x3780u,
  0x3800u, 0x3880u, 0x3900u, 0x3980u, 0x3A00u, 0x3A80u, 0x3B00u, 0x3B80u, 0x3C00u, 0x3C80u, 0x3D00u, 0x3D80u, 0x3E00u, 0x3E80u, 0x3F00u, 0x3F80u,
  0x4000u, 0x4080u, 0x4100u, 0x4180u, 0x4200u, 0x4280u, 0x4300u, 0x4380u, 0x4400u, 0x4480u, 0x4500u, 0x4580u, 0x4600u, 0x4680u, 0x4700u, 0x4780u,
  0x4800u, 0x4880u, 0x4900u, 0x4980u, 0x4A00u, 0x4A80u, 0x4B00u, 0x4B80u, 0x4C00u, 0x4C80u, 0x4D00u, 0x4D80u, 0x4E00u, 0x4E80u, 0x4F00u, 0x4F80u,
  0x5000u, 0x5080u, 0x5100u, 0x5180u, 0x5200u, 0x5280u, 0x5300u, 0x5380u, 0x5400u, 0x5480u, 0x5500u, 0x5580u, 0x5600u, 0x5680u, 0x5700u, 0x5780u,
  0x5800u, 0x5880u, 0x5900u, 0x5980u, 0x5A00u, 0x5A80u, 0x5B00u, 0x5B80u, 0x5C00u, 0x5C80u, 0x5D00u, 0x5D80u, 0x5E00u, 0x5E80u, 0x5F00u, 0x7E00u,
  0x8000u, 0x9800u, 0x9C00u, 0x9E00u, 0xA000u, 0xA100u, 0xA200u, 0xA300u, 0xA400u, 0xA480u, 0xA500u, 0xA580u, 0xA600u, 0xA680u, 0xA700u, 0xA780u,
  0xA800u, 0xA880u, 0xA900u, 0xA980u, 0xAA00u, 0xAA80u, 0xAB00u, 0xAB80u, 0xAC00u, 0xAC80u, 0xAD00u, 0xAD80u, 0xAE00u, 0xAE80u, 0xAF00u, 0xAF80u,
  0xB000u, 0xB080u, 0xB100u, 0xB180u, 0xB200u, 0xB280u, 0xB300u, 0xB380u, 0xB400u, 0xB480u, 0xB500u, 0xB580u, 0xB600u, 0xB680u, 0xB700u, 0xB780u,
  0xB800u, 0xB880u, 0xB900u, 0xB980u, 0xBA00u, 0xBA80u, 0xBB00u, 0xBB80u, 0xBC00u, 0xBC80u, 0xBD00u, 0xBD80u, 0xBE00u, 0xBE80u, 0xBF00u, 0xBF80u,
  0xC000u, 0xC080u, 0xC100u, 0xC180u, 0xC200u, 0xC280u, 0xC300u, 0xC380u, 0xC400u, 0xC480u, 0xC500u, 0xC580u, 0xC600u, 0xC680u, 0xC700u, 0xC780u,
  0xC800u, 0xC880u, 0xC900u, 0xC980u, 0xCA00u, 0xCA80u, 0xCB00u, 0xCB80u, 0xCC00u, 0xCC80u, 0xCD00u, 0xCD80u, 0xCE00u, 0xCE80u, 0xCF00u, 0xCF80u,
  0xD000u, 0xD080u, 0xD100u, 0xD180u, 0xD200u, 0xD280u, 0xD300u, 0xD380u, 0xD400u, 0xD480u, 0xD500u, 0xD580u, 0xD600u, 0xD680u, 0xD700u, 0xD780u,
  0xD800u, 0xD880u, 0xD900u, 0xD980u, 0xDA00u, 0xDA80u, 0xDB00u, 0xDB80u, 0xDC00u, 0xDC80u, 0xDD00u, 0xDD80u, 0xDE00u, 0xDE80u, 0xDF00u, 0x7E00u
};

inline uint dory_fp8_hx(uint lane) { return ((lane & 8u) >> 1u) | ((lane & 1u) << 1u); }
inline uint dory_fp8_hy(uint lane) { return ((lane & 16u) >> 2u) | ((lane >> 1u) & 3u); }

inline float dory_fp8_scale(const device uchar* s, uint scale_dtype, ulong idx) {
  if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];
  if (scale_dtype == 1u) return float(reinterpret_cast<const device bfloat*>(s)[idx]);
  return float(reinterpret_cast<const device half*>(s)[idx]);
}

inline ushort4 dory_fp8_u32_to_h4(uint q) {
  return ushort4(k_dory_fp8_f16[q & 0xFFu], k_dory_fp8_f16[(q >> 8u) & 0xFFu],
                 k_dory_fp8_f16[(q >> 16u) & 0xFFu], k_dory_fp8_f16[q >> 24u]);
}

inline float4 dory_fp8_u32_to_f4(uint q) {
  return float4(as_type<half>(k_dory_fp8_f16[q & 0xFFu]),
                as_type<half>(k_dory_fp8_f16[(q >> 8u) & 0xFFu]),
                as_type<half>(k_dory_fp8_f16[(q >> 16u) & 0xFFu]),
                as_type<half>(k_dory_fp8_f16[q >> 24u]));
}

inline half4 dory_fp8_bf4_to_h4(const device bfloat* p) {
  return half4(float4(*reinterpret_cast<const device bfloat4*>(p)));
}

// 32 cols/TG (4 SGs x 8 cols), 64-K step (4x uint loads, 2 steps/128-K block), 0-ULP bit-exact to r16/r32 (6,528...
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_m3_r8(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DoryFp8M3Args& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint XS = 136u;
  constexpr uint WS = 68u;
  alignas(8) threadgroup half xs[8 * XS];     // 2,176 B
  alignas(8) threadgroup half ws[4 * 8 * WS]; // 4,352 B -> 6,528 B <= 8 KB

  const uint row0 = tg.y * 8u;
  const uint o_sg = tg.x * 32u + sg * 8u;
  if (row0 >= a.rows || tg.x * 32u >= a.n) return;

  const uint ro = lane >> 2u;
  const uint ko = (lane & 3u) * 16u;
  const bool live_w = (o_sg + ro) < a.n;
  threadgroup half* w8 = ws + sg * (8u * WS);
  const ulong w_row_base = ulong(o_sg + ro) * a.k;

  simdgroup_matrix<float, 8, 8> tot(0.0f);
  if (a.rows - row0 < 8u) {
    for (uint i = tid; i < 8u * 32u; i += 128u) {
      const uint rr = i >> 5u;
      const uint c4 = (i & 31u) << 2u;
      if (row0 + rr >= a.rows) *(threadgroup half4*)(xs + rr * XS + c4) = half4(0.0h);
    }
  }

  const uint sb_row = o_sg / a.row_block;
  const uint live_rows = min(8u, a.rows - row0);

  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < live_rows * 32u; i += 128u) {
      const uint rr = i >> 5u;
      const uint c4 = (i & 31u) << 2u;
      *(threadgroup half4*)(xs + rr * XS + c4) =
          dory_fp8_bf4_to_h4(X + ulong(row0 + rr) * a.x_stride + k_base + c4);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> part(0.0f);
    for (uint kk = 0u; kk < 2u; ++kk) {
      const uint k_off = kk * 64u;
      const device uint* wp = reinterpret_cast<const device uint*>(W + w_row_base + k_base + k_off + ko);
      threadgroup ushort4* wd = reinterpret_cast<threadgroup ushort4*>(w8 + ro * WS + ko);
      if (live_w) {
        const uint q0 = wp[0], q1 = wp[1], q2 = wp[2], q3 = wp[3];
        wd[0] = dory_fp8_u32_to_h4(q0);
        wd[1] = dory_fp8_u32_to_h4(q1);
        wd[2] = dory_fp8_u32_to_h4(q2);
        wd[3] = dory_fp8_u32_to_h4(q3);
      } else {
        wd[0] = ushort4(0u);
        wd[1] = ushort4(0u);
        wd[2] = ushort4(0u);
        wd[3] = ushort4(0u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint m = 0u; m < 8u; ++m) {
        simdgroup_matrix<half, 8, 8> a0, b0;
        simdgroup_load(a0, xs + k_off + m * 8u, XS);
        simdgroup_load(b0, w8 + m * 8u, WS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(part, a0, b0, part);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sc = (o_sg < a.n) ? dory_fp8_scale(S, a.scale_dtype, ulong(sb_row) * a.kb + cb) : 0.0f;
    tot.thread_elements()[0] = fma(sc, part.thread_elements()[0], tot.thread_elements()[0]);
    tot.thread_elements()[1] = fma(sc, part.thread_elements()[1], tot.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp8_hx(lane), hy = dory_fp8_hy(lane);
  const uint r = row0 + hy;
  if (r < a.rows) {
    if (o_sg + hx < a.n) Y[ulong(r) * a.y_stride + o_sg + hx] = bfloat(tot.thread_elements()[0]);
    if (o_sg + hx + 1u < a.n) Y[ulong(r) * a.y_stride + o_sg + hx + 1u] = bfloat(tot.thread_elements()[1]);
  }
}

// 64 cols/TG (4 SGs x 16 cols), 16 rows/TG, 6.75 KB TG <= 8 KB, 0-ULP bit-exact to r8 and r32.
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_m3_r16(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DoryFp8M3Args& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint XS = 136u;
  constexpr uint WS = 20u;
  alignas(8) threadgroup half xs[16 * XS];     // 4352 B
  alignas(8) threadgroup half ws[4 * 16 * WS]; // 2560 B -> 6.75 KB <= 8 KB

  const uint row0 = tg.y * 16u;
  const uint o_sg = tg.x * 64u + sg * 16u;
  if (row0 >= a.rows || tg.x * 64u >= a.n) return;

  const uint ro = lane >> 1u;
  const uint ko = (lane & 1u) * 8u;
  const bool live_w = (o_sg + ro) < a.n;
  threadgroup half* w16 = ws + sg * (16u * WS);
  const ulong w_row_base = ulong(o_sg + ro) * a.k;

  simdgroup_matrix<float, 8, 8> t00(0.0f), t01(0.0f), t10(0.0f), t11(0.0f);
  const uint sb_row = o_sg / a.row_block;

  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    for (uint i = tid; i < 16u * 32u; i += 128u) {
      const uint rr = i >> 5u;
      const uint c4 = (i & 31u) << 2u;
      *(threadgroup half4*)(xs + rr * XS + c4) =
          (row0 + rr < a.rows) ? dory_fp8_bf4_to_h4(X + ulong(row0 + rr) * a.x_stride + k_base + c4)
                               : half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<float, 8, 8> p00(0.0f), p01(0.0f), p10(0.0f), p11(0.0f);
    for (uint kk = 0u; kk < 8u; ++kk) {
      threadgroup ushort4* wd = reinterpret_cast<threadgroup ushort4*>(w16 + ro * WS + ko);
      if (live_w) {
        const device uint* wp = reinterpret_cast<const device uint*>(W + w_row_base + k_base + kk * 16u + ko);
        wd[0] = dory_fp8_u32_to_h4(wp[0]);
        wd[1] = dory_fp8_u32_to_h4(wp[1]);
      } else {
        wd[0] = ushort4(0u); wd[1] = ushort4(0u);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);

      #pragma unroll
      for (uint k2 = 0u; k2 < 2u; ++k2) {
        simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
        simdgroup_load(a0, xs + kk * 16u + k2 * 8u, XS);
        simdgroup_load(a1, xs + 8u * XS + kk * 16u + k2 * 8u, XS);
        simdgroup_load(b0, w16 + k2 * 8u, WS, ulong2(0, 0), true);
        simdgroup_load(b1, w16 + 8u * WS + k2 * 8u, WS, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(p00, a0, b0, p00);
        simdgroup_multiply_accumulate(p01, a0, b1, p01);
        simdgroup_multiply_accumulate(p10, a1, b0, p10);
        simdgroup_multiply_accumulate(p11, a1, b1, p11);
      }
      simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float sc = (o_sg < a.n) ? dory_fp8_scale(S, a.scale_dtype, ulong(sb_row) * a.kb + cb) : 0.0f;
    t00.thread_elements()[0] = fma(sc, p00.thread_elements()[0], t00.thread_elements()[0]);
    t00.thread_elements()[1] = fma(sc, p00.thread_elements()[1], t00.thread_elements()[1]);
    t01.thread_elements()[0] = fma(sc, p01.thread_elements()[0], t01.thread_elements()[0]);
    t01.thread_elements()[1] = fma(sc, p01.thread_elements()[1], t01.thread_elements()[1]);
    t10.thread_elements()[0] = fma(sc, p10.thread_elements()[0], t10.thread_elements()[0]);
    t10.thread_elements()[1] = fma(sc, p10.thread_elements()[1], t10.thread_elements()[1]);
    t11.thread_elements()[0] = fma(sc, p11.thread_elements()[0], t11.thread_elements()[0]);
    t11.thread_elements()[1] = fma(sc, p11.thread_elements()[1], t11.thread_elements()[1]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  const uint hx = dory_fp8_hx(lane), hy = dory_fp8_hy(lane);
  const bool c00 = (o_sg + hx) < a.n, c01 = (o_sg + hx + 1u) < a.n;
  const bool c10 = (o_sg + 8u + hx) < a.n, c11 = (o_sg + 9u + hx) < a.n;
  const uint r0 = row0 + hy, r1 = row0 + 8u + hy;
  if (r0 < a.rows) {
    const ulong yrow = ulong(r0) * a.y_stride + o_sg;
    if (c00) Y[yrow + hx] = bfloat(t00.thread_elements()[0]);
    if (c01) Y[yrow + hx + 1u] = bfloat(t00.thread_elements()[1]);
    if (c10) Y[yrow + 8u + hx] = bfloat(t01.thread_elements()[0]);
    if (c11) Y[yrow + 9u + hx] = bfloat(t01.thread_elements()[1]);
  }
  if (r1 < a.rows) {
    const ulong yrow = ulong(r1) * a.y_stride + o_sg;
    if (c00) Y[yrow + hx] = bfloat(t10.thread_elements()[0]);
    if (c01) Y[yrow + hx + 1u] = bfloat(t10.thread_elements()[1]);
    if (c10) Y[yrow + 8u + hx] = bfloat(t11.thread_elements()[0]);
    if (c11) Y[yrow + 9u + hx] = bfloat(t11.thread_elements()[1]);
  }
}

// Single-W-read 32-row x 64-col 2Mx4N tile (8 SGs = 256 thr, ONLY 8 acc matrices/SG -> zero spill, 6.75 KB TG <=...
template <bool ARGMAX_MODE>
inline void dory_fp8_m3_r32_2mx4n_core(
    const device bfloat* X,
    const device uchar* W,
    const device uchar* S,
    const device float* eff,
    device bfloat* Y,
    device DoryFp8ArgmaxPair* partial,
    constant DoryFp8M3Args& a,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane,
    threadgroup half* xs,
    threadgroup half* ws) {
  constexpr uint XS = 68u;
  constexpr uint WS = 20u;
  const uint row0 = tg.y * 32u;
  if (row0 >= a.rows || tg.x * 64u >= a.n) return;

  const uint m_sg = sg >> 2u;           // 0 (rows 0..15) or 1 (rows 16..31)
  const uint n_sg = sg & 3u;            // 0..3 (16 cols each = 64 cols)
  const uint o_sg = tg.x * 64u + n_sg * 16u;
  const uint w_row = tid >> 2u;         // 0..63 output col inside TG
  const uint w_col4 = (tid & 3u) << 2u; // 0, 4, 8, 12 (1 uint = 4 FP8 bytes per thread)
  const bool live_w = (tg.x * 64u + w_row) < a.n;
  const ulong w_base = ulong(tg.x * 64u + w_row) * a.k;
  const uint w_tile = w_row >> 4u;
  const uint w_ro = w_row & 15u;
  threadgroup half* w16 = ws + n_sg * (16u * WS);

  simdgroup_matrix<float, 8, 8> t00(0.0f), t01(0.0f), t10(0.0f), t11(0.0f);
  const uint sb_row = o_sg / a.row_block;

  for (uint cb = 0u; cb < a.kb; ++cb) {
    const uint k_base = cb * 128u;
    simdgroup_matrix<float, 8, 8> p00(0.0f), p01(0.0f), p10(0.0f), p11(0.0f);
    for (uint half_k = 0u; half_k < 2u; ++half_k) {
      const uint kh_base = k_base + half_k * 64u;
      for (uint i = tid; i < 32u * 16u; i += 256u) {
        const uint rr = i >> 4u;
        const uint c4 = (i & 15u) << 2u;
        *(threadgroup half4*)(xs + rr * XS + c4) =
            (row0 + rr < a.rows) ? dory_fp8_bf4_to_h4(X + ulong(row0 + rr) * a.x_stride + kh_base + c4)
                                 : half4(0.0h);
      }
      for (uint kk = 0u; kk < 4u; ++kk) {
        const uint k_off = kh_base + kk * 16u;
        const uint q = live_w ? *reinterpret_cast<const device uint*>(W + w_base + k_off + w_col4) : 0u;
        *reinterpret_cast<threadgroup ushort4*>(ws + (w_tile * 16u + w_ro) * WS + w_col4) =
            live_w ? dory_fp8_u32_to_h4(q) : ushort4(0u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint k2 = 0u; k2 < 2u; ++k2) {
          simdgroup_matrix<half, 8, 8> a0, a1, b0, b1;
          simdgroup_load(a0, xs + (m_sg * 16u) * XS + kk * 16u + k2 * 8u, XS);
          simdgroup_load(a1, xs + (m_sg * 16u + 8u) * XS + kk * 16u + k2 * 8u, XS);
          simdgroup_load(b0, w16 + k2 * 8u, WS, ulong2(0, 0), true);
          simdgroup_load(b1, w16 + 8u * WS + k2 * 8u, WS, ulong2(0, 0), true);
          simdgroup_multiply_accumulate(p00, a0, b0, p00);
          simdgroup_multiply_accumulate(p01, a0, b1, p01);
          simdgroup_multiply_accumulate(p10, a1, b0, p10);
          simdgroup_multiply_accumulate(p11, a1, b1, p11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }
    const float sc = (o_sg < a.n) ? dory_fp8_scale(S, a.scale_dtype, ulong(sb_row) * a.kb + cb) : 0.0f;
    t00.thread_elements()[0] = fma(sc, p00.thread_elements()[0], t00.thread_elements()[0]);
    t00.thread_elements()[1] = fma(sc, p00.thread_elements()[1], t00.thread_elements()[1]);
    t01.thread_elements()[0] = fma(sc, p01.thread_elements()[0], t01.thread_elements()[0]);
    t01.thread_elements()[1] = fma(sc, p01.thread_elements()[1], t01.thread_elements()[1]);
    t10.thread_elements()[0] = fma(sc, p10.thread_elements()[0], t10.thread_elements()[0]);
    t10.thread_elements()[1] = fma(sc, p10.thread_elements()[1], t10.thread_elements()[1]);
    t11.thread_elements()[0] = fma(sc, p11.thread_elements()[0], t11.thread_elements()[0]);
    t11.thread_elements()[1] = fma(sc, p11.thread_elements()[1], t11.thread_elements()[1]);
  }

  const uint hx = dory_fp8_hx(lane), hy = dory_fp8_hy(lane);
  const uint c0 = o_sg + hx, c1 = o_sg + 8u + hx;
  if (!ARGMAX_MODE) {
    const bool c00 = c0 < a.n, c01 = (c0 + 1u) < a.n;
    const bool c10 = c1 < a.n, c11 = (c1 + 1u) < a.n;
    const uint r0 = row0 + m_sg * 16u + hy;
    const uint r1 = r0 + 8u;
    if (r0 < a.rows) {
      const ulong yrow = ulong(r0) * a.y_stride + o_sg;
      if (c00) Y[yrow + hx] = bfloat(t00.thread_elements()[0]);
      if (c01) Y[yrow + hx + 1u] = bfloat(t00.thread_elements()[1]);
      if (c10) Y[yrow + 8u + hx] = bfloat(t01.thread_elements()[0]);
      if (c11) Y[yrow + 9u + hx] = bfloat(t01.thread_elements()[1]);
    }
    if (r1 < a.rows) {
      const ulong yrow = ulong(r1) * a.y_stride + o_sg;
      if (c00) Y[yrow + hx] = bfloat(t10.thread_elements()[0]);
      if (c01) Y[yrow + hx + 1u] = bfloat(t10.thread_elements()[1]);
      if (c10) Y[yrow + 8u + hx] = bfloat(t11.thread_elements()[0]);
      if (c11) Y[yrow + 9u + hx] = bfloat(t11.thread_elements()[1]);
    }
    return;
  }

  threadgroup float* rv = reinterpret_cast<threadgroup float*>(ws); // [8][64] = 2048 B <= 2560 B
  const float e00 = (c0 < a.n) ? eff[c0] : 0.0f;
  const float e01 = (c0 + 1u < a.n) ? eff[c0 + 1u] : 0.0f;
  const float e10 = (c1 < a.n) ? eff[c1] : 0.0f;
  const float e11 = (c1 + 1u < a.n) ? eff[c1 + 1u] : 0.0f;
  const uint n_tgs = (a.n + 63u) >> 6u;

  for (uint mb = 0u; mb < 2u; ++mb) {
    for (uint hb = 0u; hb < 2u; ++hb) {
      const uint rbase = row0 + mb * 16u + hb * 8u;
      if (rbase >= a.rows) break;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (m_sg == mb) {
        const auto m0 = (hb == 0u) ? t00 : t10;
        const auto m1 = (hb == 0u) ? t01 : t11;
        rv[hy * 64u + n_sg * 16u + hx] = (c0 < a.n) ? (float(bfloat(m0.thread_elements()[0])) * e00) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + hx + 1u] = (c0 + 1u < a.n) ? (float(bfloat(m0.thread_elements()[1])) * e01) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + 8u + hx] = (c1 < a.n) ? (float(bfloat(m1.thread_elements()[0])) * e10) : -INFINITY;
        rv[hy * 64u + n_sg * 16u + 9u + hx] = (c1 + 1u < a.n) ? (float(bfloat(m1.thread_elements()[1])) * e11) : -INFINITY;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (sg < 8u && (rbase + sg) < a.rows) {
        const float v0 = rv[sg * 64u + lane];
        const float v1 = rv[sg * 64u + 32u + lane];
        float bv = (v1 > v0) ? v1 : v0;
        uint bi = tg.x * 64u + ((v1 > v0) ? (32u + lane) : lane);
        for (ushort off = 16u; off > 0u; off >>= 1u) {
          const float ov = simd_shuffle_xor(bv, off);
          const uint oi = simd_shuffle_xor(bi, off);
          if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) partial[ulong(rbase + sg) * n_tgs + tg.x] = { bv, bi };
      }
    }
  }
}

[[kernel, max_total_threads_per_threadgroup(256)]] void tf_dory_fp8_m3_r32(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    device bfloat* Y [[buffer(3)]],
    constant DoryFp8M3Args& a [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  alignas(8) threadgroup half xs[32 * 68];     // 4352 B
  alignas(8) threadgroup half ws[4 * 16 * 20]; // 2560 B -> 6.75 KB <= 8 KB
  dory_fp8_m3_r32_2mx4n_core<false>(X, W, S, nullptr, Y, nullptr, a, tg, tid, sg, lane, xs, ws);
}

// Fused m=1 Block-FP8 lm_head + logit_eff + TG argmax (2 rows/thr, 16-byte loads, 32 cols/TG, 128 thr).
[[kernel, max_total_threads_per_threadgroup(128)]] void tf_dory_fp8_m3_m1_argmax(
    const device bfloat* X [[buffer(0)]],
    const device uchar* W [[buffer(1)]],
    const device uchar* S [[buffer(2)]],
    const device float* eff [[buffer(3)]],
    device DoryFp8ArgmaxPair* partial [[buffer(4)]],
    constant DoryFp8M3Args& a [[buffer(5)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  const uint row_pair = tid >> 3u;
  const uint k_lane = tid & 7u;
  const uint o0 = tg_x * 32u + row_pair * 2u;
  const uint o1 = o0 + 1u;
  const bool ok0 = o0 < a.n;
  const bool ok1 = o1 < a.n;
  const ulong b0 = ulong(o0) * a.k + k_lane * 16u;
  const ulong b1 = ulong(o1) * a.k + k_lane * 16u;
  const uint sb = o0 / a.row_block;

  float acc0 = 0.0f, acc1 = 0.0f;
  if (ok1) {
    for (uint cb = 0u; cb < a.kb; ++cb) {
      const uint k0 = cb * 128u + k_lane * 16u;
      const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(X + k0);
      const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
      const float sc = dory_fp8_scale(S, a.scale_dtype, ulong(sb) * a.kb + cb);
      const device uint* wp0 = reinterpret_cast<const device uint*>(W + b0 + cb * 128u);
      const device uint* wp1 = reinterpret_cast<const device uint*>(W + b1 + cb * 128u);
      const float p0 = dot(dory_fp8_u32_to_f4(wp0[0]), x0) + dot(dory_fp8_u32_to_f4(wp0[1]), x1)
                     + dot(dory_fp8_u32_to_f4(wp0[2]), x2) + dot(dory_fp8_u32_to_f4(wp0[3]), x3);
      const float p1 = dot(dory_fp8_u32_to_f4(wp1[0]), x0) + dot(dory_fp8_u32_to_f4(wp1[1]), x1)
                     + dot(dory_fp8_u32_to_f4(wp1[2]), x2) + dot(dory_fp8_u32_to_f4(wp1[3]), x3);
      acc0 = fma(sc, p0, acc0);
      acc1 = fma(sc, p1, acc1);
    }
  } else if (ok0) {
    for (uint cb = 0u; cb < a.kb; ++cb) {
      const uint k0 = cb * 128u + k_lane * 16u;
      const device bfloat4* xp = reinterpret_cast<const device bfloat4*>(X + k0);
      const float4 x0 = float4(xp[0]), x1 = float4(xp[1]), x2 = float4(xp[2]), x3 = float4(xp[3]);
      const float sc = dory_fp8_scale(S, a.scale_dtype, ulong(sb) * a.kb + cb);
      const device uint* wp0 = reinterpret_cast<const device uint*>(W + b0 + cb * 128u);
      const float p0 = dot(dory_fp8_u32_to_f4(wp0[0]), x0) + dot(dory_fp8_u32_to_f4(wp0[1]), x1)
                     + dot(dory_fp8_u32_to_f4(wp0[2]), x2) + dot(dory_fp8_u32_to_f4(wp0[3]), x3);
      acc0 = fma(sc, p0, acc0);
    }
  }
  acc0 += simd_shuffle_xor(acc0, 1); acc0 += simd_shuffle_xor(acc0, 2); acc0 += simd_shuffle_xor(acc0, 4);
  acc1 += simd_shuffle_xor(acc1, 1); acc1 += simd_shuffle_xor(acc1, 2); acc1 += simd_shuffle_xor(acc1, 4);

  float bv = -INFINITY;
  uint bi = 0xFFFFFFFFu;
  if (k_lane == 0u) {
    if (ok0) { bv = float(bfloat(acc0)) * eff[o0]; bi = o0; }
    if (ok1) {
      const float v1 = float(bfloat(acc1)) * eff[o1];
      if (v1 > bv || (v1 == bv && o1 < bi)) { bv = v1; bi = o1; }
    }
  }
  for (ushort off = 16u; off > 0u; off >>= 1u) {
    const float ov = simd_shuffle_xor(bv, off);
    const uint oi = simd_shuffle_xor(bi, off);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  threadgroup float sv[4];
  threadgroup uint si[4];
  if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u) {
    float fv = sv[0]; uint fi = si[0];
    for (uint s = 1u; s < 4u; ++s) {
      if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) { fv = sv[s]; fi = si[s]; }
    }
    partial[tg_x] = { fv, fi };
  }
}
