// Thor (sm_110a) native W4A4 routed NVFP4 experts on tcgen05 (kind::mxf4nvf4.block_scale.block16, 1,030 TFLOPS):
//   - Consumes existing BLK=576 packed NVFP4 weights directly (ZERO extra VRAM at load!).
//   - Zero-bank-conflict uint4 + 4-lane warp-shuffle unpack from BLK=576 -> 128B-swizzled FP4 + 32x128b.warpx4 SFA.
//   - Per-token dynamic global scale for X (eliminates cross-token outlier dynamic range collapse!).
//   - UP   (tf_thor_up_w4a4):   SMEM+TMEM-resident W_fp4 (128 KiB) + SFA (128 TMEM cols) loaded & unpacked ONCE per
//                               (expert, tile) with L2::evict_first on W so Thor's 32 MiB L2 stays 100% dedicated to
//                               18 MiB X_fp4! Dedicated BPROD (TMA gather4 only) + dedicated SFPROD (XSF only) warps
//                               run 100% concurrently! 16 fast-SFU epilogue warps write contiguous permuted NVFP4
//                               outputs with st.global.cs!
//   - DOWN (tf_thor_down_w4a4): TPU=8 (1024 out ch/CTA, 2 CTAs/expert), N=128 rows/chunk, double-buffered contiguous
//                               permuted B_fp4 (2 x 32 KiB) in SMEM, 4 fast-unpack warps (zero bank conflicts),
//                               3-buffer D ring, Y16 streaming stores!
//   - 100% deterministic per-slot output, 0 spills (LOCAL:0 STACK:0).
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace tf_thor_w4a4 {

using namespace tf_thor;

constexpr int W4_BLK = 576;
constexpr int W4_KST = 256;                      // 256 FP4 inputs per K-stage = 128 bytes/row (exact 128B swizzle!)
constexpr int W4_KG_ST = 8;                      // 8 k32 blocks per K-stage
constexpr int W4_N = 128;                        // 128 token rows per chunk (1,028.5 TFLOPS peak on sm_110a!)
constexpr int W4_WRAW = 4 * W4_KG_ST * W4_BLK;   // 18,432 bytes (18 KiB) raw BLK=576 per 128-ch tile per K256-stage
constexpr int W4_WFP4 = 128 * 128;               // 16,384 bytes (16 KiB) unpacked 128B-swizzled FP4 weights
constexpr int W4_BFP4 = W4_N * 128;              // 16,384 bytes (16 KiB) 128B-swizzled FP4 activations
constexpr int W4_SFST = 4 * 512;                 // 2,048 bytes (2 KiB) scales for 128 rows x 256 K (4 K64-steps x 512B)

// UP warp layout (24 warps = 768 threads/CTA -> 0 spills):
//   0..3:   4 zero-bank-conflict weight unpack warps (chunk 0 only!)
//   4..19:  16 fast-SFU epilogue warps (4 quarters x 4 warps, 32 cols/warp)
//   20:     WPROD (bulk weight copy, chunk 0 only)
//   21:     BPROD (TMA gather4 X_fp4 ONLY - never stalls on XSF!)
//   22:     SFPROD (XSF __ldg loads ONLY - 100% concurrent with BPROD!)
//   23:     MMAW  (tcgen05.cp SF + tcgen05.mma.kind::mxf4nvf4.block_scale.block16)
constexpr int W4_UW = 4;
constexpr int W4_UP_EW = 16;
constexpr int W4_UP_WPROD = 20;
constexpr int W4_UP_BPROD = 21;
constexpr int W4_UP_SFPROD = 22;
constexpr int W4_UP_MMAW = 23;
constexpr int W4_UP_THREADS = 24 * 32;  // 768 threads

// DOWN warp layout (15 warps = 480 threads/CTA -> 0 spills):
//   0..3:   4 zero-bank-conflict weight unpack warps
//   4..11:  8 epilogue warps (64 cols/warp)
//   12:     WPROD
//   13:     BPROD (contiguous TMA gather4 + XSF overlapped)
//   14:     MMAW
constexpr int W4_EW = 8;
constexpr int W4_WPROD = 12;
constexpr int W4_BPROD = 13;
constexpr int W4_MMAW = 14;
constexpr int W4_THREADS = 15 * 32;  // 480 threads

// UP config: TPU=1 (128 ch/CTA), K <= 2048 (8 K256-stages), ALL K=2048 of W_fp4 (128 KiB) + SFA (128 TMEM cols)
// pinned ONCE per (expert, tile)!
// SMEM: W_fp4_all (128 KiB) + B_fp4 (3 x 16 = 48 KiB) + SFB (3 x 2 = 6 KiB) + SFA_tmp (2 x 2 = 4 KiB)
//       + W_raw (2 x 18 = 36 KiB) = 222 KiB (227,328 B <= 232,448 B)
// TMEM: D (2 x 128 = 256) + SFA_all (8 x 16 = 128) + SFB (3 x 16 = 48) = 432 <= 512!
constexpr int UP4_MAX_ST = 8;
constexpr int UP4_SB = 3;
constexpr int UP4_SWR = 2;
constexpr int UP4_ND = 2;
constexpr int UP4_SMEM = UP4_MAX_ST * W4_WFP4 + UP4_SB * (W4_BFP4 + W4_SFST) + UP4_SWR * W4_WRAW + 2 * W4_SFST;

// DOWN config: TPU=8 (1024 ch/CTA, 2 CTAs/expert), K <= 512 (2 K256-stages)
// SMEM: B_all (2 x 2 x 18 KiB = 72 KiB) + W_raw (2 x 18 KiB = 36 KiB) + W_fp4+SFA (4 x 18 KiB = 72 KiB) = 180 KiB
// TMEM: D (3 x 128 = 384) + SFB (2 x 2 x 16 = 64) + SFA (4 x 16 = 64) = 512 exact!
constexpr int DN4_TPU = 8;
constexpr int DN4_MAX_ST = 2;
constexpr int DN4_SB = 2;
constexpr int DN4_SWR = 2;
constexpr int DN4_SWR_BLK = 2;
constexpr int DN4_SWF = 4;
constexpr int DN4_ND = 3;
constexpr int DN4_SMEM = DN4_SB * DN4_MAX_ST * (W4_BFP4 + W4_SFST) + DN4_SWR * W4_WRAW + DN4_SWF * (W4_WFP4 + W4_SFST);
constexpr int DN4_SMEM_DYN =
    DN4_SB * DN4_MAX_ST * (W4_BFP4 + W4_SFST) + DN4_SWR_BLK * DN4_MAX_ST * W4_WRAW + DN4_SWF * (W4_WFP4 + W4_SFST);

static_assert(UP4_SMEM + 4096 <= 232448, "UP4 smem fits in 227 KiB");
static_assert(DN4_SMEM + 4096 <= 232448, "DN4 smem fits in 227 KiB");
static_assert(DN4_SMEM_DYN + 4096 <= 232448, "DN4 dyn smem fits in 227 KiB");

constexpr float W4_ACT_GS = 4.0f;
constexpr float W4_ACT_INV_GS = 0.25f;
constexpr float W4_ACT_GS_DIV6 = W4_ACT_GS * (1.0f / 6.0f);

#if TF_THOR_TC
__device__ __forceinline__ int div_slots(int m, int slots) {
  if (slots == 11) return (int)(((uint64_t)(uint32_t)m * 0xBA2E8BA3ULL) >> 35);
  if (slots == 10) return (int)(((uint64_t)(uint32_t)m * 0xCCCCCCCDULL) >> 35);
  if (slots == 8) return m >> 3;
  return slots ? m / slots : m;
}

__device__ __forceinline__ uint64_t evict_last4() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

__device__ __forceinline__ void gather4_hint(uint32_t dst, const void* m, int c, int r0, int r1, int r2, int r3,
                                             uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;\n" ::"r"(dst),
      "l"(m), "r"(c), "r"(r0), "r"(r1), "r"(r2), "r"(r3), "r"(b), "l"(policy)
      : "memory");
}

__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a & 0x7FFF7FFFu), "r"(b & 0x7FFF7FFFu));
  return r;
}

__device__ __forceinline__ float blk16_bf16_absmax(const uint4& a, const uint4& b) {
  const uint32_t m0 = bf16x2_absmax(a.x, a.y);
  const uint32_t m1 = bf16x2_absmax(a.z, a.w);
  const uint32_t m2 = bf16x2_absmax(b.x, b.y);
  const uint32_t m3 = bf16x2_absmax(b.z, b.w);
  uint32_t m01, m23, m;
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m01) : "r"(m0), "r"(m1));
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m23) : "r"(m2), "r"(m3));
  asm("max.bf16x2 %0, %1, %2;\n" : "=r"(m) : "r"(m01), "r"(m23));
  return fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
}

__device__ __forceinline__ uint64_t sdesc_sf(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)(128u >> 4) << 16) | ((uint64_t)(128u >> 4) << 32) |
         (1ull << 46);
}

__host__ __device__ constexpr uint32_t idesc_nvf4(uint32_t n) {
  return (1u << 7) | (1u << 10) | ((n >> 3) << 17) | (0u << 23) | ((128u >> 4) << 24);
}

__device__ __forceinline__ void cp_sf_e(uint32_t tmem_col, uint64_t sdesc) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n" ::"r"(tmem_col),
      "l"(sdesc)
      : "memory");
}

__device__ __forceinline__ void mma_nvf4_e(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa,
                                           uint32_t sfb, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc)
      : "memory");
}

__device__ __forceinline__ uint32_t cvt_e2m1x2(float lo_val, float hi_val) {
  uint32_t out;
  asm("{\n\t.reg .b8 q;\n\tcvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\n\tcvt.u32.u8 %0, q;\n\t}\n"
      : "=r"(out)
      : "f"(hi_val), "f"(lo_val));
  return out;
}

__device__ __forceinline__ uint32_t cvt_e4m3_byte(float v) {
  uint16_t h;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h) : "f"(0.0f), "f"(v));
  return static_cast<uint32_t>(h & 0xFFu);
}

__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
  const uint32_t t = ((b & 0x7Fu) << 4) | ((b & 0x80u) << 8);
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(t), "r"(0x7B807B80u), "r"(0x80008000u));
  return __uint_as_float(r << 16);
}

__device__ __forceinline__ uint32_t unpack_k32_word(uint32_t w) {
  uint32_t e = w & 0x0000FFFFu;
  uint32_t o = w >> 16;
  e = (e | (e << 8)) & 0x00FF00FFu;
  e = (e | (e << 4)) & 0x0F0F0F0Fu;
  o = (o | (o << 8)) & 0x00FF00FFu;
  o = (o | (o << 4)) & 0x0F0F0F0Fu;
  return e | (o << 4);
}

// 4-warp unpack of one K256-stage (32 BLK=576 blocks = 128 ch x 256 K) -> 128B-swizzled FP4 + 32x128b.warpx4 SFA:
// Avoids warp shuffles inside the inner K-loop (faster than uint4+transpose on sm_110a: DOWN 3.37ms vs 4.22ms!).
template <bool GATED, bool CONTIG = false>
__device__ __forceinline__ void unpack_w_stage4(const uint8_t* __restrict__ raw, uint8_t* __restrict__ w_fp4,
                                                uint8_t* __restrict__ sfa, int gc, int q, int lane, int st_off = 0,
                                                int kg_stride = W4_KG_ST) {
  const int r_out = 32 * q + lane;
  const int r_in = GATED ? (16 * (q & 1) + (lane & 15)) : lane;
  const int j = r_in >> 3, gq = r_in & 7;
  const int s0_off = 512 + (((r_in >> 1) & 3) * 16 + j * 2 + (r_in & 1));
  const int row_sw = r_out & 7;
  uint8_t* const dst_row = w_fp4 + r_out * 128;

#pragma unroll
  for (int step = 0; step < 4; ++step) {
    uint32_t sf_word = 0u;
#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int g = step * 2 + sub;
      if (g < gc) {
        const uint8_t* blk_ptr;
        if constexpr (GATED) {
          const int blk = q >> 1;
          const int part = lane >> 4;
          blk_ptr = raw + (((blk * W4_KG_ST + g) * 2 + part) * W4_BLK);
        } else if constexpr (CONTIG) {
          blk_ptr = raw + ((q * kg_stride + st_off + g) * W4_BLK);
        } else {
          blk_ptr = raw + ((q * W4_KG_ST + g) * W4_BLK);
        }
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(blk_ptr) + gq * 16 + j;
        const uint32_t u0 = unpack_k32_word(wu[0]);
        const uint32_t u1 = unpack_k32_word(wu[4]);
        const uint32_t u2 = unpack_k32_word(wu[8]);
        const uint32_t u3 = unpack_k32_word(wu[12]);
        uint4 out_v;
        out_v.x = __byte_perm(u0, u1, 0x5410u);
        out_v.y = __byte_perm(u2, u3, 0x5410u);
        out_v.z = __byte_perm(u0, u1, 0x7632u);
        out_v.w = __byte_perm(u2, u3, 0x7632u);
        *reinterpret_cast<uint4*>(dst_row + ((g ^ row_sw) << 4)) = out_v;
        const uint32_t sc0 = blk_ptr[s0_off];
        const uint32_t sc1 = blk_ptr[s0_off + 8];
        sf_word |= (sc0 | (sc1 << 8)) << (sub * 16);
      } else {
        *reinterpret_cast<uint4*>(dst_row + ((g ^ row_sw) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    *reinterpret_cast<uint32_t*>(sfa + step * 512 + lane * 16 + q * 4) = sf_word;
  }
}

__device__ __forceinline__ int member_at4_w4(const int (&mr)[4], int col) {
  const int blk = col >> 5;
  const int v = blk == 0 ? mr[0] : blk == 1 ? mr[1] : blk == 2 ? mr[2] : mr[3];
  return __shfl_sync(FULL, v, col & 31);
}
__device__ __forceinline__ float fval_at4(const float (&fv)[4], int col) {
  const int blk = col >> 5;
  const float v = blk == 0 ? fv[0] : blk == 1 ? fv[1] : blk == 2 ? fv[2] : fv[3];
  return __shfl_sync(FULL, v, col & 31);
}

__device__ __forceinline__ void st_if_cs_b32(void* p, uint32_t v, bool on) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q st.global.cs.b32 [%0], %1;\n\t}" ::"l"(p), "r"(v),
               "r"((uint32_t)on));
}

template <int COLS>
__device__ __forceinline__ void epi_up_fp4(const uint32_t (&v)[COLS], float alpha, int n0, int cnt, int c_first,
                                           float ig_mine, int lane, int tile, int q,
                                           uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N,
                                           float limit) {
  const bool hi = lane >= 16;
  const int sub = lane & 15;
  const int ch16 = tile * 64 + q * 16;
  const int blk_idx = ch16 >> 4;
  const int byte_off = ch16 >> 1;
  const int q_stride = N >> 1;
  const int sf_stride = N >> 4;
#pragma unroll
  for (int i = 0; i < COLS; i += 2) {
    if (n0 + i >= cnt) break;
    const float g0 = __uint_as_float(v[i]) * alpha;
    const float g1 = __uint_as_float(v[i + 1]) * alpha;
    const float o = __shfl_xor_sync(FULL, hi ? g0 : g1, 16);
    const int n = n0 + i + (hi ? 1 : 0);
    const float ig = __shfl_sync(FULL, ig_mine, n & 31);
    float gate = (hi ? o : g0) * ig;
    float up = (hi ? g1 : o) * ig;
    if (limit > 0.f) {
      gate = fminf(gate, limit);
      up = fminf(fmaxf(up, -limit), limit);
    }
    const float y = __fmul_rn(gate, __fdividef(up, __fadd_rn(1.0f, __expf(-gate))));

    float amax = fabsf(y);
    amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 8));
    amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));

    const uint32_t sf8 = cvt_e4m3_byte(amax * W4_ACT_GS_DIV6);
    const float sff = e4m3_to_f32(sf8);
    const float mul = sff != 0.0f ? __fdividef(W4_ACT_GS, sff) : 0.0f;
    const float yq = y * mul;
    const float yq_hi = __shfl_xor_sync(FULL, yq, 1);
    const uint32_t b = cvt_e2m1x2(yq, yq_hi);
    const uint32_t b_next = __shfl_down_sync(FULL, b, 2);
    const uint32_t b2 = b | (b_next << 8);
    const uint32_t b2_next = __shfl_down_sync(FULL, b2, 4);
    const uint32_t w0 = b2 | (b2_next << 16);
    const uint32_t w1 = __shfl_down_sync(FULL, w0, 8);

    if (sub == 0 && n < cnt) {
      const size_t pos = (size_t)(c_first + n);
      uint2* dst_q = reinterpret_cast<uint2*>(out_q + pos * q_stride + byte_off);
      asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst_q), "r"(w0), "r"(w1));
      asm volatile("st.global.cs.u8 [%0], %1;" ::"l"(out_sf + pos * sf_stride + blk_idx), "r"(sf8));
    }
  }
}

template <int COLS, bool Y16>
__device__ __forceinline__ void epi_down_w4(const uint32_t (&v)[COLS], float alpha, int n0, int cnt,
                                            const int (&mr)[2], int lane, int ch, void* __restrict__ out, int N) {
  const float ascale = alpha * W4_ACT_INV_GS;
  if constexpr (Y16) {
    const bool odd = (lane & 1) != 0;
    uint8_t* const row0 = reinterpret_cast<uint8_t*>(out) + 2 * ((size_t)N + (size_t)(ch & ~1));
    const uint32_t rowb = 4u * (uint32_t)N;
#pragma unroll
    for (int i = 0; i < COLS; i += 2) {
      if (n0 + i >= cnt) break;
      const float a0 = __uint_as_float(v[i]) * ascale;
      const float a1 = __uint_as_float(v[i + 1]) * ascale;
      const float o = __shfl_xor_sync(FULL, odd ? a0 : a1, 1);
      const int n = n0 + i + (odd ? 1 : 0);
      const int pr = __shfl_sync(FULL, ((n >> 5) & 1) ? mr[1] : mr[0], n & 31);
      const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? o : a0, odd ? a1 : o);
      st_if_cs_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
    }
  } else {
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
      const int n = n0 + i;
      if (n >= cnt) break;
      const int pr = __shfl_sync(FULL, ((n >> 5) & 1) ? mr[1] : mr[0], n & 31);
      reinterpret_cast<float*>(out)[(size_t)pr * N + ch] = __uint_as_float(v[i]) * ascale;
    }
  }
}
#endif

// Per-row BF16 -> NVFP4 activation quantization (gs=16, exact per-token dynamic global scale!):
__device__ __forceinline__ void quant_rows_impl(const __nv_bfloat16* __restrict__ X, int x_stride, int M, int K,
                                                uint8_t* __restrict__ XQ, uint8_t* __restrict__ XSF,
                                                float* __restrict__ XINVGS) {
#if TF_THOR_TC
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r = blockIdx.x * 4 + warp;
  if (r >= M) return;
  const __nv_bfloat16* const xrow = X + (size_t)r * x_stride;
  const int nblk = K >> 4;

  float amax = 0.0f;
  if (nblk <= 128) {
    uint4 v0[4], v1[4];
    float bmax[4];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int blk = b * 32 + lane;
      if (blk < nblk) {
        const __nv_bfloat16* p = xrow + blk * 16;
        v0[b] = *reinterpret_cast<const uint4*>(p);
        v1[b] = *reinterpret_cast<const uint4*>(p + 8);
        const float m = blk16_bf16_absmax(v0[b], v1[b]);
        bmax[b] = m;
        amax = fmaxf(amax, m);
      } else {
        bmax[b] = 0.0f;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, off));
    const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
    const float gs_div6 = gs * (1.0f / 6.0f);
    const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    if (lane == 0) XINVGS[r] = inv_gs;
    uint8_t* const qrow = XQ + (size_t)r * (K >> 1);
    uint8_t* const sfrow = XSF + (size_t)r * nblk;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int blk = b * 32 + lane;
      if (blk < nblk) {
        const uint32_t sf8 = cvt_e4m3_byte(bmax[b] * gs_div6);
        const float sff = e4m3_to_f32(sf8);
        const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0[b]);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1[b]);
        uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 f0 = __bfloat1622float2(p0[i]);
          const float2 f1 = __bfloat1622float2(p1[i]);
          w0 |= cvt_e2m1x2(f0.x * mul, f0.y * mul) << (8 * i);
          w1 |= cvt_e2m1x2(f1.x * mul, f1.y * mul) << (8 * i);
        }
        *reinterpret_cast<uint2*>(qrow + blk * 8) = make_uint2(w0, w1);
        sfrow[blk] = static_cast<uint8_t>(sf8);
      }
    }
  } else {
    for (int blk = lane; blk < nblk; blk += 32) {
      const uint4 a = *reinterpret_cast<const uint4*>(xrow + blk * 16);
      const uint4 b = *reinterpret_cast<const uint4*>(xrow + blk * 16 + 8);
      amax = fmaxf(amax, blk16_bf16_absmax(a, b));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, off));
    const float gs = amax > 0.0f ? __fdividef(448.0f * 6.0f, amax) : 0.0f;
    const float gs_div6 = gs * (1.0f / 6.0f);
    const float inv_gs = amax > 0.0f ? (amax * (1.0f / (448.0f * 6.0f))) : 0.0f;
    if (lane == 0) XINVGS[r] = inv_gs;
    uint8_t* const qrow = XQ + (size_t)r * (K >> 1);
    uint8_t* const sfrow = XSF + (size_t)r * nblk;
    for (int blk = lane; blk < nblk; blk += 32) {
      const uint4 a = *reinterpret_cast<const uint4*>(xrow + blk * 16);
      const uint4 b = *reinterpret_cast<const uint4*>(xrow + blk * 16 + 8);
      const float bm = blk16_bf16_absmax(a, b);
      const uint32_t sf8 = cvt_e4m3_byte(bm * gs_div6);
      const float sff = e4m3_to_f32(sf8);
      const float mul = sff != 0.0f ? __fdividef(gs, sff) : 0.0f;
      const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&a);
      const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&b);
      uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f0 = __bfloat1622float2(p0[i]);
        const float2 f1 = __bfloat1622float2(p1[i]);
        w0 |= cvt_e2m1x2(f0.x * mul, f0.y * mul) << (8 * i);
        w1 |= cvt_e2m1x2(f1.x * mul, f1.y * mul) << (8 * i);
      }
      *reinterpret_cast<uint2*>(qrow + blk * 8) = make_uint2(w0, w1);
      sfrow[blk] = static_cast<uint8_t>(sf8);
    }
  }
#else
  __trap();
#endif
}

// UP W4A4 persistent CTA body (SMEM+TMEM-resident W_up + split BPROD/SFPROD + 16 fast epilogue warps):
template <bool DYN>
__device__ __forceinline__ void body_up_w4a4_impl(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS,
                                                  int sf_stride, int slots, const uint8_t* __restrict__ W,
                                                  const float* __restrict__ scale, int KG, int NB,
                                                  const int* __restrict__ items, const int* __restrict__ counts,
                                                  const int* __restrict__ members, uint8_t* __restrict__ out_q,
                                                  uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
                                                  const CUtensorMap* tmx_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int CW = W4_N / 4;  // 32 cols/epilogue warp (16 epilogue warps!)
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  // Barriers:
  //   bfull[UP4_SB] (arrive count 2: BPROD TMA expect_tx + SFPROD XSF arrive -> 100% concurrent warps!),
  //   bempty[UP4_SB], sfempty[UP4_SB],
  //   wrfull[UP4_SWR], wrempty[UP4_SWR],
  //   wffull[UP4_MAX_ST], sfaempty[2], wdone,
  //   dfull[UP4_ND], dempty[UP4_ND] (, ufull[UQ] if DYN)
  __shared__ __align__(8) uint64_t bars[3 * UP4_SB + 2 * UP4_SWR + UP4_MAX_ST + 2 + 1 + 2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int xrows_b[W4_N];
  __shared__ int xrows_sf[W4_N];
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* wfp4 = smem;                                       // 128 KiB
  uint8_t* bmem = wfp4 + UP4_MAX_ST * W4_WFP4;                // 48 KiB
  uint8_t* sfb_sm = bmem + UP4_SB * W4_BFP4;                  // 6 KiB
  uint8_t* sfa_sm = sfb_sm + UP4_SB * W4_SFST;                // 4 KiB
  uint8_t* wraw = sfa_sm + 2 * W4_SFST;                       // 36 KiB

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_SB;
  const uint32_t sfempty = bempty + 8 * UP4_SB;
  const uint32_t wrfull = sfempty + 8 * UP4_SB;
  const uint32_t wrempty = wrfull + 8 * UP4_SWR;
  const uint32_t wffull = wrempty + 8 * UP4_SWR;
  const uint32_t sfaempty = wffull + 8 * UP4_MAX_ST;
  const uint32_t wdone = sfaempty + 16;
  const uint32_t dfull = wdone + 8;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;

  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_SB; ++i) {
      bar_init(bfull + 8 * i, 2);  // 1: BPROD gather4 expect_tx, 1: SFPROD XSF arrive
      bar_init(bempty + 8 * i, 1);
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_SWR; ++i) {
      bar_init(wrfull + 8 * i, 1);
      bar_init(wrempty + 8 * i, W4_UW);
    }
    for (int i = 0; i < UP4_MAX_ST; ++i) bar_init(wffull + 8 * i, W4_UW);
    for (int i = 0; i < 2; ++i) bar_init(sfaempty + 8 * i, 1);
    bar_init(wdone, 1);
    for (int i = 0; i < UP4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_UP_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_UP_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfa_base = tb + 256;
  const uint32_t tsfb_base = tb + 384;

  if (warp < W4_UW) {
    int wi = 0, un = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      bar_wait(wdone, (un & 1) ^ 1);
      for (int st = 0; st < nst; ++st, ++wi) {
        const int rslot = wi % UP4_SWR;
        const int aslot = wi & 1;
        const int gc = min(W4_KG_ST, KG - st * W4_KG_ST);
        bar_wait(wrfull + 8 * rslot, (wi / UP4_SWR) & 1);
        bar_wait(sfaempty + 8 * aslot, ((wi >> 1) & 1) ^ 1);
        unpack_w_stage4<true>(wraw + rslot * W4_WRAW, wfp4 + st * W4_WFP4, sfa_sm + aslot * W4_SFST, gc, warp, lane);
        proxy_fence();
        __syncwarp();
        if (lane == 0) {
          bar_arrive(wrempty + 8 * rslot);
          bar_arrive(wffull + 8 * st);
        }
      }
      ++un;
    }
  } else if (warp < W4_UW + W4_UP_EW) {
    const int w = warp - W4_UW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T, tile = u - iu * T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++di) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        // Each epilogue warp owns only 32 columns [c0 .. c0+31] -> 4x fewer member/XINVGS loads & divs!
        float ig_mine = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int m = __ldg(members + c_first + idx);
            ig_mine = __ldg(XINVGS + div_slots(m, slots));
          }
        }
        const int db = di % UP4_ND;
        bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
        tc_after();
        if (c0 < nm) {
#pragma unroll
          for (int h = 0; h < CW / 16; ++h) {
            uint32_t v[16];
            ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
            if (h + 1 == CW / 16) {
              tc_before();
              __syncwarp();
              if (lane == 0) bar_arrive(dempty + 8 * db);
            }
            epi_up_fp4<16>(v, alpha, c0 + 16 * h, c_cnt, c_first, ig_mine, lane, tile, q, out_q, out_sf, N, limit);
          }
        } else {
          tc_before();
          __syncwarp();
          if (lane == 0) bar_arrive(dempty + 8 * db);
        }
      }
    }
  } else if (warp == W4_UP_WPROD) {
    if (lane == 0) {
      const uint64_t pol = evict_first();
      int wi = 0, seq = 0, s_static = 0;
      for (;;) {
        int u;
        Item im;
        if constexpr (DYN) {
          u = fetch_active_u(items, skip, T, units, dyn_ctr, s_static, im);
          push_dyn_u<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = (int)(blockIdx.x + (seq++) * gridDim.x);
          if (u >= units) break;
          im = item_of(items, u / T, skip);
          if (im.cnt <= 0) continue;
        }
        const int iu = u / T, tile = u - iu * T;
        for (int st = 0; st < nst; ++st, ++wi) {
          const int rslot = wi % UP4_SWR;
          const int g0 = st * W4_KG_ST, gc = min(W4_KG_ST, KG - g0);
          bar_wait(wrempty + 8 * rslot, ((wi / UP4_SWR) & 1) ^ 1);
          const uint32_t ws = su32(wraw + rslot * W4_WRAW);
          const uint32_t fb = wrfull + 8 * rslot;
          bar_expect(fb, (uint32_t)(2 * gc * 2 * BLK));
          for (int blk = 0; blk < 2; ++blk) {
            const size_t cb = (size_t)im.e * NB + tile * 2 + blk;
            bulk(ws + blk * W4_KG_ST * 2 * BLK, W + (cb * KG + g0) * (2 * BLK),
                 (uint32_t)(gc * 2 * BLK), fb, pol);
          }
        }
      }
    }
  } else if (warp == W4_UP_BPROD) {
    // Dedicated TMA gather4 warp with L2::evict_last on 16 MiB X_fp4 (never stalls on XSF!)
    const uint64_t pol_x = evict_last4();
    int bi = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        __syncwarp();
        for (int n = lane; n < c_cnt; n += 32) {
          const int m = __ldg(members + c_first + n);
          xrows_b[n] = div_slots(m, slots);
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = xrows_b[min(4 * lane + i, c_cnt - 1)];
        const uint32_t bytes = (uint32_t)ng * 512u;
        for (int st = 0; st < nst; ++st, ++bi) {
          const int bslot = bi % UP4_SB;
          bar_wait(bempty + 8 * bslot, ((bi / UP4_SB) & 1) ^ 1);
          if (lane == 0) bar_expect(bfull + 8 * bslot, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + bslot * W4_BFP4) + (uint32_t)lane * 512u;
            gather4_hint(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * bslot, pol_x);
          }
        }
      }
    }
  } else if (warp == W4_UP_SFPROD) {
    // Dedicated XSF loader warp (runs 100% concurrently with BPROD gather4!)
    int bi = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        __syncwarp();
        for (int n = lane; n < c_cnt; n += 32) {
          const int m = __ldg(members + c_first + n);
          xrows_sf[n] = div_slots(m, slots);
        }
        __syncwarp();
        int sf_r[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) sf_r[g] = (g * 32 + lane < c_cnt) ? xrows_sf[g * 32 + lane] : -1;
        for (int st = 0; st < nst; ++st, ++bi) {
          const int bslot = bi % UP4_SB;
          bar_wait(sfempty + 8 * bslot, ((bi / UP4_SB) & 1) ^ 1);
          uint8_t* const sdst = sfb_sm + bslot * W4_SFST;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            uint4 sv = (sf_r[g] >= 0)
                ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)sf_r[g] * sf_stride + st * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint32_t*>(sdst + 0 * 512 + lane * 16 + g * 4) = sv.x;
            *reinterpret_cast<uint32_t*>(sdst + 1 * 512 + lane * 16 + g * 4) = sv.y;
            *reinterpret_cast<uint32_t*>(sdst + 2 * 512 + lane * 16 + g * 4) = sv.z;
            *reinterpret_cast<uint32_t*>(sdst + 3 * 512 + lane * 16 + g * 4) = sv.w;
          }
          proxy_fence();
          __syncwarp();
          if (lane == 0) bar_arrive(bfull + 8 * bslot);
        }
      }
    }
  } else {
    int bi = 0, wi = 0, di = 0, un = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      const uint32_t wpar = un & 1;
      for (int c = 0; c < nchunks; ++c, ++di) {
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        const int db = di % UP4_ND;
        bar_wait(dempty + 8 * db, ((di / UP4_ND) & 1) ^ 1);
        const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
        for (int st = 0; st < nst; ++st, ++bi) {
          const int bslot = bi % UP4_SB;
          if (c == 0) {
            const int aslot = wi & 1;
            bar_wait(wffull + 8 * st, wpar);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + aslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + st * 16;
#pragma unroll
            for (int s = 0; s < 4; ++s) cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
            commit_e(sfaempty + 8 * aslot);
            ++wi;
          }
          bar_wait(bfull + 8 * bslot, (bi / UP4_SB) & 1);
          tc_after();
          const uint32_t sfb_s = su32(sfb_sm + bslot * W4_SFST);
          const uint32_t tsfa = tsfa_base + st * 16;
          const uint32_t tsfb = tsfb_base + bslot * 16;
          const uint32_t as = su32(wfp4 + st * W4_WFP4);
          const uint32_t bs = su32(bmem + bslot * W4_BFP4);
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
          commit_e(sfempty + 8 * bslot);  // release sfb_sm immediately so SFPROD runs ahead!
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                       (st | s) != 0);
          }
          commit_e(bempty + 8 * bslot);
        }
        commit_e(dfull + 8 * db);
      }
      commit_e(wdone);
      ++un;
    }
  }
  tc_before();
  __syncthreads();
  if (warp == W4_UP_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  if constexpr (DYN) finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

__device__ __forceinline__ void body_up_w4a4(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS,
                                             int sf_stride, int slots, const uint8_t* __restrict__ W,
                                             const float* __restrict__ scale, int KG, int NB,
                                             const int* __restrict__ items, const int* __restrict__ counts,
                                             const int* __restrict__ members, uint8_t* __restrict__ out_q,
                                             uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
                                             const CUtensorMap* tmx_fp4) {
  body_up_w4a4_impl<false>(XSF, XINVGS, sf_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_sf, N,
                           limit, skip, n_items, tmx_fp4, nullptr);
}

// DOWN W4A4 persistent CTA body (TPU=8, double-buffered contiguous B_fp4, 4 fast-unpack warps, 3-buffer D, Y16):
template <bool Y16, bool DYN>
__device__ __forceinline__ void body_down_w4a4_impl(const uint8_t* __restrict__ XSF, int sf_stride,
                                                    const uint8_t* __restrict__ W, const float* __restrict__ scale,
                                                    int KG, int NB, const int* __restrict__ items,
                                                    const int* __restrict__ counts, const int* __restrict__ members,
                                                    void* __restrict__ out, int N, int skip, int n_items,
                                                    const CUtensorMap* tmx_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int CW = W4_N / 2;
  constexpr int UQ = 64;
  constexpr int SWR_N = DYN ? DN4_SWR_BLK : DN4_SWR;
  constexpr int SWR_STRIDE = DYN ? (DN4_MAX_ST * W4_WRAW) : W4_WRAW;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN4_SB + 2 * SWR_N + 2 * DN4_SWF + 2 * DN4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                                   // 64 KiB
  uint8_t* wfp4 = bmem + DN4_SB * DN4_MAX_ST * W4_BFP4;                   // 64 KiB
  uint8_t* sfa_sm = wfp4 + DN4_SWF * W4_WFP4;                             // 8 KiB
  uint8_t* sfb_sm = sfa_sm + DN4_SWF * W4_SFST;                           // 8 KiB
  uint8_t* wraw = sfb_sm + DN4_SB * DN4_MAX_ST * W4_SFST;                 // 36 KiB (72 KiB if DYN)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN4_SB;
  const uint32_t wrfull = bempty + 8 * DN4_SB;
  const uint32_t wrempty = wrfull + 8 * SWR_N;
  const uint32_t wffull = wrempty + 8 * SWR_N;
  const uint32_t wfempty = wffull + 8 * DN4_SWF;
  const uint32_t dfull = wfempty + 8 * DN4_SWF;
  const uint32_t dempty = dfull + 8 * DN4_ND;
  const uint32_t ufull = dempty + 8 * DN4_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const int TU = (T + DN4_TPU - 1) / DN4_TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN4_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < SWR_N; ++i) {
      bar_init(wrfull + 8 * i, 1);
      bar_init(wrempty + 8 * i, W4_UW);
    }
    for (int i = 0; i < DN4_SWF; ++i) {
      bar_init(wffull + 8 * i, W4_UW);
      bar_init(wfempty + 8 * i, 1);
    }
    for (int i = 0; i < DN4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp < W4_UW) {
    int ih = 0, ih_ck = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN4_TPU, un_)) continue;
      const int nt = un_.nt;
      const int nchunks = (un_.im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        for (int k = 0; k < nt; ++k) {
          const int rslot_ck = ih_ck % SWR_N;
          if constexpr (DYN) {
            bar_wait(wrfull + 8 * rslot_ck, (ih_ck / SWR_N) & 1);
          }
          for (int st = 0; st < nst; ++st, ++ih) {
            const int rslot = DYN ? rslot_ck : (ih % SWR_N);
            const int fslot = ih % DN4_SWF;
            const int gc = min(W4_KG_ST, KG - st * W4_KG_ST);
            if constexpr (!DYN) bar_wait(wrfull + 8 * rslot, (ih / SWR_N) & 1);
            bar_wait(wfempty + 8 * fslot, ((ih / DN4_SWF) & 1) ^ 1);
            unpack_w_stage4<false, DYN>(wraw + rslot * SWR_STRIDE, wfp4 + fslot * W4_WFP4, sfa_sm + fslot * W4_SFST, gc,
                                        warp, lane, st * W4_KG_ST, KG);
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
              if constexpr (!DYN) bar_arrive(wrempty + 8 * rslot);
              bar_arrive(wffull + 8 * fslot);
            }
          }
          if constexpr (DYN) {
            __syncwarp();
            if (lane == 0) bar_arrive(wrempty + 8 * rslot_ck);
            ++ih_ck;
          }
        }
      }
    }
  } else if (warp < W4_UW + W4_EW) {
    const int w = warp - W4_UW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN4_TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        // Each epilogue warp owns only 64 columns [c0 .. c0+63] -> 2x fewer member loads!
        int mr[2];
        if (c0 < nm) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int idx = c0 + b * 32 + lane;
            mr[b] = idx < c_cnt ? __ldg(members + c_first + idx) : 0;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN4_ND;
          bar_wait(dfull + 8 * db, (di / DN4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch = (t0 + k) * 128 + q * 32 + lane;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              epi_down_w4<16, Y16>(v, alpha, c0 + 16 * h, c_cnt, mr, lane, ch, out, N);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  } else if (warp == W4_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih = 0, ih_ck = 0, seq = 0;
      for (;;) {
        int u;
        Unit un_;
        if constexpr (DYN) {
          for (;;) {
            u = atomicAdd(&dyn_ctr[0], 1);
            if (u >= units || unit_at(items, skip, u, T, TU, DN4_TPU, un_)) break;
          }
          push_dyn_u<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = (int)(blockIdx.x + (seq++) * gridDim.x);
          if (u >= units) break;
          if (!unit_at(items, skip, u, T, TU, DN4_TPU, un_)) continue;
        }
        const Item im = un_.im;
        const int tile = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + W4_N - 1) / W4_N;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k) {
            if constexpr (DYN) {
              const int rslot = ih_ck % SWR_N;
              bar_wait(wrempty + 8 * rslot, ((ih_ck / SWR_N) & 1) ^ 1);
              const uint32_t ws = su32(wraw + rslot * SWR_STRIDE);
              const uint32_t fb = wrfull + 8 * rslot;
              const size_t cb0 = (size_t)im.e * NB + (tile + k) * 4;
              const uint32_t total_b = (uint32_t)(4 * KG * BLK);
              bar_expect(fb, total_b);
              bulk(ws, W + cb0 * KG * BLK, total_b, fb, pol);
              ++ih_ck;
            } else {
              for (int st = 0; st < nst; ++st, ++ih) {
                const int rslot = ih % SWR_N;
                const int g0 = st * W4_KG_ST, gc = min(W4_KG_ST, KG - g0);
                bar_wait(wrempty + 8 * rslot, ((ih / SWR_N) & 1) ^ 1);
                const uint32_t ws = su32(wraw + rslot * SWR_STRIDE);
                const uint32_t fb = wrfull + 8 * rslot;
                bar_expect(fb, (uint32_t)(4 * gc * BLK));
                for (int blk = 0; blk < 4; ++blk) {
                  const size_t cb = (size_t)im.e * NB + (tile + k) * 4 + blk;
                  bulk(ws + blk * W4_KG_ST * BLK, W + (cb * KG + g0) * BLK, (uint32_t)(gc * BLK), fb, pol);
                }
              }
            }
          }
        }
      }
    }
  } else if (warp == W4_BPROD) {
    // Stream act_q with L2::evict_first so 42 MiB single-use activations never evict W_down from Thor's 32 MiB L2!
    const uint64_t pol_act = evict_first();
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN4_TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN4_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN4_SB) & 1) ^ 1);
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) r[i] = c_first + min(4 * lane + i, c_cnt - 1);
        const uint32_t total_bytes = (uint32_t)(nst * ng) * 512u;
        if (lane == 0) bar_expect(bfull + 8 * bslot, total_bytes);
        __syncwarp();
        if (lane < ng) {
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4) + (uint32_t)lane * 512u;
            gather4_hint(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * bslot, pol_act);
          }
        }
        for (int st = 0; st < nst; ++st) {
          uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST;
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int idx = g * 32 + lane;
            uint4 sv = (idx < c_cnt)
                ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * sf_stride + st * 16))
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint32_t*>(sdst + 0 * 512 + lane * 16 + g * 4) = sv.x;
            *reinterpret_cast<uint32_t*>(sdst + 1 * 512 + lane * 16 + g * 4) = sv.y;
            *reinterpret_cast<uint32_t*>(sdst + 2 * 512 + lane * 16 + g * 4) = sv.z;
            *reinterpret_cast<uint32_t*>(sdst + 3 * 512 + lane * 16 + g * 4) = sv.w;
          }
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
      }
    }
  } else {
    int ih = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, DN4_TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN4_SB;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN4_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN4_ND;
          bar_wait(dempty + 8 * db, ((di / DN4_ND) & 1) ^ 1);
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st, ++ih) {
            const int fslot = ih % DN4_SWF;
            bar_wait(wffull + 8 * fslot, (ih / DN4_SWF) & 1);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + fslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + fslot * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + fslot * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
            commit_e(wfempty + 8 * fslot);
          }
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == W4_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  if constexpr (DYN) finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

template <bool Y16>
__device__ __forceinline__ void body_down_w4a4(const uint8_t* __restrict__ XSF, int sf_stride,
                                               const uint8_t* __restrict__ W, const float* __restrict__ scale, int KG,
                                               int NB, const int* __restrict__ items, const int* __restrict__ counts,
                                               const int* __restrict__ members, void* __restrict__ out, int N, int skip,
                                               int n_items, const CUtensorMap* tmx_fp4) {
  body_down_w4a4_impl<Y16, false>(XSF, sf_stride, W, scale, KG, NB, items, counts, members, out, N, skip, n_items,
                                  tmx_fp4, nullptr);
}

}  // namespace tf_thor_w4a4
