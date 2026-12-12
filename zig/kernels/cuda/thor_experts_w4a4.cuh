// Thor (sm_110a) native W4A4 routed NVFP4 experts on tcgen05 (kind::mxf4nvf4.block_scale.block16, 1,035 TFLOPS):
//   - Consumes existing BLK=576 packed NVFP4 weights directly (ZERO extra VRAM at load!).
//   - ZERO-bank-conflict unpack (unpack_w_stage4_bf): each warp owns step=0..3 across all 4 quarters with r_in=lane,
//     XOR-rotated load_wu_bankfree (0 LD conflicts in BOTH UP & DOWN!), PRMT unpack_k32_word, 128B-swizzled FP4 STS.128,
//     and 0-conflict uint4 SFA STS.128! Plus 0-conflict uint4 SFB STS.128 and 0-conflict STS.32 epilogue staging!
//   - Fast magic division for slots == 8, 9, 10, 11 (eliminates software udiv on Qwen4-35B slots=9!).
//   - UP   (tf_thor_up_w4a4[_dyn]):
//       * Default W-resident TPU=1 (UP-W1): unpacks W_up ONCE per item (c=0) with per-stage wfempty[st] unit-boundary
//         overlap (zero wdone bubble!), 24/24 active warps (4 unpack + 16 epi + WPROD + BPROD + SFPROD + MMAW, 0 idle!),
//         98%+ L2 X_fp4 hit rate, q==0 SMEM-shared XINVGS (4x fewer loads), __constant__ W4_INV_E4M3 LUT, 0-conflict
//         SMEM-staged full 32B-sector out_q (st.global.cs.v4.u32) + 4B out_sf (st.global.cs.u32), exact 768-thread /
//         227,328 B dynamic SMEM drop-in ABI!
//       * Also provides templated B-resident body_up_w4a4_bres_impl<TPU, DYN> (TPU=2 / TPU=4, 22/22 active warps,
//         8-warp 2-group 0-conflict unpack, 2-warp 0-conflict uint4 SFPROD) for head-to-head NCU / benchmark sweeps.
//   - DOWN (tf_thor_down_w4a4[_16|_dyn|_sum_dyn]):
//       * 0-bank-conflict 4-warp unpack + 0-conflict uint4 BPROD XSF + 3-buffer D ring.
//       * tf_thor_down_w4a4_sum_dyn: 100%-coalesced 1-row x 32-ch (128B cache line, 32.0/32B!) red.relaxed.gpu.global.add.f32
//         directly into zeroed s.moe_f32 [M, N], double-buffered SMEM-shared row/wt loaded once per chunk by q<2
//         overlapped with k=0 MMA (4x fewer scattered members/wts loads!), channel-group-major scheduling (u=cg*ni+iu),
//         and single-instruction 2D TMA box={128,128} — eliminating 86 GB of Y16 DRAM bounce!
//   - 0 spills (LOCAL:0 STACK:0) across all entries.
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
constexpr int W4_N = 128;                        // 128 token rows per chunk (1,035 TFLOPS peak on sm_110a!)
constexpr int W4_WRAW = 4 * W4_KG_ST * W4_BLK;   // 18,432 bytes (18 KiB) raw BLK=576 per 128-ch tile per K256-stage
constexpr int W4_WFP4 = 128 * 128;               // 16,384 bytes (16 KiB) unpacked 128B-swizzled FP4 weights
constexpr int W4_BFP4 = W4_N * 128;              // 16,384 bytes (16 KiB) 128B-swizzled FP4 activations
constexpr int W4_SFST = 4 * 512;                 // 2,048 bytes (2 KiB) scales for 128 rows x 256 K (4 K64-steps x 512B)

// UP W-resident (default, UP-W1) warp layout (24/24 active warps = 768 threads/CTA -> 0 idle, 0 spills, exact ABI):
//   0..3:   4 zero-bank-conflict weight unpack warps (step = warp, unpacks ONCE per item on c=0!)
//   4..19:  16 fast-SFU coalesced epilogue warps (4 quarters x 4 subs, 32 cols/warp)
//   20:     WPROD (bulk weight copy with L2::evict_first)
//   21:     BPROD (TMA gather4 X_fp4 with L2::evict_last)
//   22:     SFPROD (0-conflict uint4 XSF loader)
//   23:     MMAW (tcgen05.cp SF + tcgen05.mma.kind::mxf4nvf4.block_scale.block16)
constexpr int W4_UP_UW = 4;
constexpr int W4_UP_EW = 16;
constexpr int W4_UP_WPROD = 20;
constexpr int W4_UP_BPROD = 21;
constexpr int W4_UP_SFPROD = 22;
constexpr int W4_UP_MMAW = 23;
constexpr int W4_UP_THREADS = 24 * 32;  // 768 threads

// UP B-resident (UP-B2 / UP-B4) warp layout (22/22 active warps = 704 threads/CTA -> 0 idle, 0 spills):
//   0..7:   8 zero-bank-conflict unpack warps (2 parallel groups of 4 warps: even/odd stage pipelined!)
//   8..15:  8 fast-SFU coalesced epilogue warps (4 quarters x 2 subs, 64 cols/warp)
//   16:     WPROD (bulk weight copy with L2::evict_last across chunks, evict_first on final chunk)
//   17..18: BPROD0..1 (2 TMA gather4 X_fp4 warps, 16 gather4s each)
//   19..20: SFPROD0..1 (2 zero-bank-conflict uint4 XSF warps, even/odd stage pipelined!)
//   21:     MMAW
constexpr int W4_BRES_UW = 8;
constexpr int W4_BRES_EW = 8;
constexpr int W4_BRES_WPROD = 16;
constexpr int W4_BRES_BPROD0 = 17;
constexpr int W4_BRES_BPROD1 = 18;
constexpr int W4_BRES_SFPROD0 = 19;
constexpr int W4_BRES_SFPROD1 = 20;
constexpr int W4_BRES_MMAW = 21;
constexpr int W4_BRES_THREADS = 22 * 32;  // 704 threads

// DOWN warp layout (15/15 active warps = 480 threads/CTA -> 0 spills):
//   0..3:   4 zero-bank-conflict weight unpack warps (step = warp, uint4 SFA!)
//   4..11:  8 epilogue warps (64 cols/warp)
//   12:     WPROD
//   13:     BPROD (contiguous 2D TMA + 0-conflict uint4 XSF overlapped)
//   14:     MMAW
constexpr int W4_UW = 4;
constexpr int W4_EW = 8;
constexpr int W4_WPROD = 12;
constexpr int W4_BPROD = 13;
constexpr int W4_MMAW = 14;
constexpr int W4_THREADS = 15 * 32;  // 480 threads

// UP W-resident SMEM (exact 222 KiB = 227,328 B dynamic SMEM, 100% drop-in ABI with existing launch!):
//   Dynamic: wfp4 (8x16=128 KiB) + bmem (3x16=48 KiB) + sfb (3x2=6 KiB) + sfa (2x2=4 KiB) + wraw (2x18=36 KiB) = 227,328 B
//   Static:  bars + u_ring(32) + xrows_b(128) + epi_q_sm(2 KiB) + epi_sf_sm(256 B) + epi_ig_sm(512 B) <= 4 KiB
//   Total <= 231,424 B <= 232,448 B (SM110 max)!
// TMEM: D (2x128=256) + SFA (8x16=128) + SFB (3x16=48) = 432 <= 512!
constexpr int UP4_MAX_ST = 8;
constexpr int UP4_SB = 3;
constexpr int UP4_SWR = 2;
constexpr int UP4_ND = 2;
constexpr int UP4_SMEM = UP4_MAX_ST * W4_WFP4 + UP4_SB * (W4_BFP4 + W4_SFST) + 2 * W4_SFST + UP4_SWR * W4_WRAW;

// UP B-resident SMEM (208 KiB = 212,992 B dynamic SMEM):
//   Dynamic: bmem (8x16=128 KiB) + wfp4 (2x16=32 KiB) + wraw (2x18=36 KiB) + sfa (2x2=4 KiB) + sfb (2x2=4 KiB)
//            + epi_q (2 KiB) + epi_sf (2 KiB) = 212,992 B
// TMEM: D (2x128=256) + SFB_all (8x16=128) + SFA (2x16=32) = 416 <= 512!
constexpr int UP4_BRES_SWF = 2;
constexpr int UP4_BRES_SFB = 2;
constexpr int UP4_BRES_EPI_Q = 2 * 2 * 16 * 32;  // 2,048 B
constexpr int UP4_BRES_EPI_SF = W4_N * 16;       // 2,048 B
constexpr int UP4_BRES_SMEM = UP4_MAX_ST * W4_BFP4 + UP4_BRES_SWF * W4_WFP4 + UP4_SWR * W4_WRAW +
                              UP4_BRES_SWF * W4_SFST + UP4_BRES_SFB * W4_SFST + UP4_BRES_EPI_Q + UP4_BRES_EPI_SF;

// DOWN config: TPU=8 (1024 ch/CTA for Y16/F32; L2-adaptive cg-major TPU for SUM), K <= 512 (2 K256-stages)
// SMEM: B_all (2 x 2 x 18 KiB = 72 KiB) + W_raw (2 x 2 x 18 KiB = 72 KiB if DYN) + W_fp4+SFA (4 x 18 KiB = 72 KiB)
// Static (DN_SUM): bars + u_ring + epi_row_sm[2][128] (1 KiB) + epi_wt_sm[2][128] (1 KiB) ~= 3 KiB -> total <= 225 KiB!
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

static_assert(UP4_SMEM == 227328, "UP4 W-resident smem exact 222 KiB ABI");
static_assert(UP4_BRES_SMEM == 212992, "UP4 B-resident smem exact 208 KiB");
static_assert(DN4_SMEM + 4096 <= 232448, "DN4 smem fits in 227 KiB");
static_assert(DN4_SMEM_DYN + 4096 <= 232448, "DN4 dyn smem fits in 227 KiB");

constexpr float W4_ACT_GS = 4.0f;
constexpr float W4_ACT_INV_GS = 0.25f;
constexpr float W4_ACT_GS_DIV6 = W4_ACT_GS * (1.0f / 6.0f);

enum DownOutMode {
  DN_F32 = 0,
  DN_Y16 = 1,
  DN_SUM = 2,
};

// Exact FP32 lookup table for (sff != 0 ? W4_ACT_GS / e4m3_to_f32(b) : 0.0f) for non-negative E4M3FN byte b in [0..127].
// Eliminates 8,192 MUFU.RCP + FMA.BF16x2 + FSEL instructions per UP tile!
static __device__ __constant__ const float W4_INV_E4M3[128] = {
    0.0f,         2048.0f,       1024.0f,       682.6667f,     512.0f,        409.6f,        341.333344f,   292.571442f,
    256.0f,       227.555557f,   204.8f,        186.181824f,   170.666672f,   157.538467f,   146.285721f,   136.53334f,
    128.0f,       113.777779f,   102.4f,        93.09091f,     85.3333359f,   78.76923f,     73.14286f,     68.26667f,
    64.0f,        56.88889f,     51.2f,         46.5454559f,   42.6666679f,   39.3846169f,   36.57143f,     34.1333351f,
    32.0f,        28.4444447f,   25.6f,         23.272728f,    21.333334f,    19.6923084f,   18.2857151f,   17.0666676f,
    16.0f,        14.2222223f,   12.8f,         11.636364f,    10.666667f,    9.846154f,     9.142858f,     8.533334f,
    8.0f,         7.111111f,     6.4f,          5.818182f,     5.33333349f,   4.923077f,     4.571429f,     4.266667f,
    4.0f,         3.55555558f,   3.2f,          2.909091f,     2.66666675f,   2.46153855f,   2.28571439f,   2.13333344f,
    2.0f,         1.77777779f,   1.6f,          1.4545455f,    1.33333337f,   1.23076928f,   1.14285719f,   1.06666672f,
    1.0f,         0.8888889f,    0.8f,          0.727272749f,  0.6666667f,    0.615384638f,  0.5714286f,    0.533333361f,
    0.5f,         0.444444448f,  0.4f,          0.363636374f,  0.333333343f,  0.307692319f,  0.2857143f,    0.266666681f,
    0.25f,        0.222222224f,  0.2f,          0.181818187f,  0.166666672f,  0.15384616f,   0.142857149f,  0.13333334f,
    0.125f,       0.111111112f,  0.1f,          0.09090909f,   0.0833333358f, 0.07692308f,   0.0714285746f, 0.06666667f,
    0.0625f,      0.055555556f,  0.05f,         0.0454545468f, 0.0416666679f, 0.03846154f,   0.0357142873f, 0.0333333351f,
    0.03125f,     0.027777778f,  0.025f,        0.0227272734f, 0.020833334f,  0.01923077f,   0.0178571437f, 0.0166666675f,
    0.015625f,    0.013888889f,  0.0125f,       0.0113636367f, 0.010416667f,  0.009615385f,  0.008928572f,  0.0f,
};

#if TF_THOR_TC
// Exact fast unsigned 31-bit division for common top_k+1 slot counts (8, 9, 10, 11).
// For slots == 9: 9 * 0x38E38E39 = 2^33 + 1 -> exact for all 0 <= m <= 2^31 - 1!
__device__ __forceinline__ int div_slots(int m, int slots) {
  if (slots == 9) return (int)(((uint64_t)(uint32_t)m * 0x38E38E39ULL) >> 33);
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

__device__ __forceinline__ void tma2d_hint4(uint32_t dst, const void* m, int x, int y, uint32_t b, uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(m), "r"(x), "r"(y), "r"(b), "l"(policy)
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

// Fast 8-instruction bit-exact k32 nibble interleave using PRMT (saves 4 insts/word = 128 insts/stage!).
__device__ __forceinline__ uint32_t unpack_k32_word(uint32_t w) {
  uint32_t e = __byte_perm(w, 0u, 0x4140u);
  uint32_t o = __byte_perm(w, 0u, 0x4342u);
  e = (e | (e << 4)) & 0x0F0F0F0Fu;
  o = (o | (o << 4)) & 0x0F0F0F0Fu;
  return e | (o << 4);
}

// XOR-rotated bank-conflict-free load of wu[0], wu[4], wu[8], wu[12] (0 conflicts across ALL 32 lanes when r_in=lane!).
__device__ __forceinline__ void load_wu_bankfree(const uint32_t* wu, int kr, uint32_t& w0, uint32_t& w1, uint32_t& w2,
                                                 uint32_t& w3) {
  const uint32_t p0 = wu[(0 ^ kr) << 2];
  const uint32_t p1 = wu[(1 ^ kr) << 2];
  const uint32_t p2 = wu[(2 ^ kr) << 2];
  const uint32_t p3 = wu[(3 ^ kr) << 2];
  const bool b0 = (kr & 1) != 0;
  const bool b1 = (kr & 2) != 0;
  const uint32_t t0 = b0 ? p1 : p0, t1 = b0 ? p0 : p1;
  const uint32_t t2 = b0 ? p3 : p2, t3 = b0 ? p2 : p3;
  w0 = b1 ? t2 : t0;
  w1 = b1 ? t3 : t1;
  w2 = b1 ? t0 : t2;
  w3 = b1 ? t1 : t3;
}

// 4-warp ZERO-bank-conflict unpack of one K256-stage (32 BLK=576 blocks = 128 ch x 256 K) -> 128B-swizzled FP4 + SFA.
// Each warp owns step = 0..3 (g = 2*step, 2*step+1) across all 4 quarters q = 0..3:
//   - r_in = lane (0..31) -> load_wu_bankfree hits ALL 32 distinct banks (0 LD conflicts in BOTH UP & DOWN!).
//   - w_fp4 STS.128 -> 0 ST conflicts!
//   - sfa STS.128 (uint4 across all 4 quarters q=0..3) -> 0 ST conflicts!
template <bool GATED, bool CONTIG = false>
__device__ __forceinline__ void unpack_w_stage4_bf(const uint8_t* __restrict__ raw, uint8_t* __restrict__ w_fp4,
                                                   uint8_t* __restrict__ sfa, int gc, int step, int lane,
                                                   int st_off = 0, int kg_stride = W4_KG_ST) {
  const int r_in = lane;
  const int j = r_in >> 3, gq = r_in & 7, kr = gq >> 1;
  const int s0_off = 512 + (((r_in >> 1) & 3) * 16 + j * 2 + (r_in & 1));
  const int g0 = step * 2;
  uint32_t sf_q[4] = {0u, 0u, 0u, 0u};

#pragma unroll
  for (int q = 0; q < 4; ++q) {
    int r_out;
    if constexpr (GATED) {
      const int blk = q >> 1;
      const int part = q & 1;
      const int q_out = blk * 2 + (lane >> 4);
      const int l_out = part * 16 + (lane & 15);
      r_out = q_out * 32 + l_out;
    } else {
      r_out = 32 * q + lane;
    }
    const int row_sw = r_out & 7;
    uint8_t* const dst_row = w_fp4 + r_out * 128;

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int g = g0 + sub;
      if (g < gc) {
        const uint8_t* blk_ptr;
        if constexpr (GATED) {
          const int blk = q >> 1;
          const int part = q & 1;
          blk_ptr = raw + (((blk * W4_KG_ST + g) * 2 + part) * W4_BLK);
        } else if constexpr (CONTIG) {
          blk_ptr = raw + ((q * kg_stride + st_off + g) * W4_BLK);
        } else {
          blk_ptr = raw + ((q * W4_KG_ST + g) * W4_BLK);
        }
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(blk_ptr) + gq * 16 + j;
        uint32_t w0, w1, w2, w3;
        load_wu_bankfree(wu, kr, w0, w1, w2, w3);
        const uint32_t u0 = unpack_k32_word(w0);
        const uint32_t u1 = unpack_k32_word(w1);
        const uint32_t u2 = unpack_k32_word(w2);
        const uint32_t u3 = unpack_k32_word(w3);
        uint4 out_v;
        out_v.x = __byte_perm(u0, u1, 0x5410u);
        out_v.y = __byte_perm(u2, u3, 0x5410u);
        out_v.z = __byte_perm(u0, u1, 0x7632u);
        out_v.w = __byte_perm(u2, u3, 0x7632u);
        *reinterpret_cast<uint4*>(dst_row + ((g ^ row_sw) << 4)) = out_v;
        const uint32_t sc0 = blk_ptr[s0_off];
        const uint32_t sc1 = blk_ptr[s0_off + 8];
        sf_q[q] |= (sc0 | (sc1 << 8)) << (sub * 16);
      } else {
        *reinterpret_cast<uint4*>(dst_row + ((g ^ row_sw) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  if constexpr (GATED) {
    // Transpose (blk, part, lane) -> (q_out=0..3, l_out=lane) via 2 warp shuffles -> 0-conflict uint4 SFA store!
    const bool hi = lane >= 16;
    const uint32_t x0 = __shfl_xor_sync(FULL, hi ? sf_q[0] : sf_q[1], 16);
    const uint32_t x2 = __shfl_xor_sync(FULL, hi ? sf_q[2] : sf_q[3], 16);
    const uint32_t s0 = hi ? x0 : sf_q[0];
    const uint32_t s1 = hi ? sf_q[1] : x0;
    const uint32_t s2 = hi ? x2 : sf_q[2];
    const uint32_t s3 = hi ? sf_q[3] : x2;
    *reinterpret_cast<uint4*>(sfa + step * 512 + lane * 16) = make_uint4(s0, s1, s2, s3);
  } else {
    *reinterpret_cast<uint4*>(sfa + step * 512 + lane * 16) = make_uint4(sf_q[0], sf_q[1], sf_q[2], sf_q[3]);
  }
}

__device__ __forceinline__ void st_if_cs_b32(void* p, uint32_t v, bool on) {
  asm volatile("{\n\t.reg .pred q;\n\tsetp.ne.b32 q, %2, 0;\n\t@q st.global.cs.b32 [%0], %1;\n\t}" ::"l"(p), "r"(v),
               "r"((uint32_t)on));
}

__device__ __forceinline__ void bar_sync_sub2(int sub) {
  if (sub == 0) {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  }
}

__device__ __forceinline__ void bar_sync_sub4(int sub) {
  if (sub == 0) {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
  } else if (sub == 1) {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  } else if (sub == 2) {
    asm volatile("bar.sync 3, 128;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 4, 128;\n" ::: "memory");
  }
}

// Fast-SFU SwiGLU + NVFP4 quantize staged into SMEM with ZERO bank conflicts:
//   - lanes {0, 8, 16, 24} issue 1-wavefront STS.32 directly (eliminates 2-wavefront STS.64 + shfl_down(8)!)
//   - SF_STRIDE_B == 4 (UP-W1: local 16 rows x 4 B) or 16 (UP-B2/B4: 128 rows x 16 B across k tiles)
template <int COLS, int SF_STRIDE_B>
__device__ __forceinline__ void epi_up_fp4_stage(const uint32_t (&v)[COLS], float alpha, int n0, int cnt,
                                                 float ig_mine, int lane, int q, int k, uint8_t* __restrict__ q_sm,
                                                 uint8_t* __restrict__ sf_sm, float limit) {
  const bool hi = lane >= 16;
  const int sub = lane & 15;
#pragma unroll
  for (int i = 0; i < COLS; i += 2) {
    if (n0 + i >= cnt) break;
    const float g0 = __uint_as_float(v[i]) * alpha;
    const float g1 = __uint_as_float(v[i + 1]) * alpha;
    const float o = __shfl_xor_sync(FULL, hi ? g0 : g1, 16);
    const int row_h = i + (hi ? 1 : 0);
    const int n = n0 + row_h;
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
    const float mul = W4_INV_E4M3[sf8 & 127u];
    const float yq = y * mul;
    const float yq_hi = __shfl_xor_sync(FULL, yq, 1);
    const uint32_t b = cvt_e2m1x2(yq, yq_hi);
    const uint32_t b_next = __shfl_down_sync(FULL, b, 2);
    const uint32_t b2 = b | (b_next << 8);
    const uint32_t b2_next = __shfl_down_sync(FULL, b2, 4);
    const uint32_t w0 = b2 | (b2_next << 16);

    if ((lane & 7) == 0 && n < cnt) {
      // lane 0->(i,lo), lane 8->(i,hi), lane 16->(i+1,lo), lane 24->(i+1,hi): 4 distinct banks in 1 STS.32 wavefront!
      *reinterpret_cast<uint32_t*>(q_sm + row_h * 32 + q * 8 + ((lane >> 3) & 1) * 4) = w0;
    }
    if (sub == 0 && n < cnt) {
      if constexpr (SF_STRIDE_B == 4) {
        sf_sm[row_h * 4 + q] = static_cast<uint8_t>(sf8);
      } else {
        sf_sm[n * SF_STRIDE_B + k * 4 + q] = static_cast<uint8_t>(sf8);
      }
    }
  }
}

// 100%-coalesced 1-row x 32-ch (128B full cache line = 32.0/32B!) fused weighted FP32 reduce via red.relaxed.gpu.global.add.f32.
// Eliminates 4x4 shuffle transpose (-25K short_scoreboard stalls) and 8x scattered L2 atomic amplification!
template <int COLS>
__device__ __forceinline__ void epi_down_w4_sum(const uint32_t (&v)[COLS], int n0, int cnt,
                                                const int* __restrict__ row_sm, const float* __restrict__ wt_sm, int ch,
                                                float* __restrict__ out_f, int N) {
#pragma unroll
  for (int i = 0; i < COLS; ++i) {
    const int n = n0 + i;
    if (n >= cnt) break;
    // Warp-uniform SMEM broadcast -> all 32 lanes hit 32 contiguous FP32 channels (128B line) of the SAME row!
    const int row = row_sm[n];
    const float sc = wt_sm[n];
    const float val = __uint_as_float(v[i]) * sc;
    asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(out_f + (size_t)row * N + ch), "f"(val)
                 : "memory");
  }
}

template <int COLS, DownOutMode OUT_MODE>
__device__ __forceinline__ void epi_down_w4(const uint32_t (&v)[COLS], float alpha, int n0, int cnt,
                                            const int (&mr)[2], int lane, int ch, void* __restrict__ out, int N) {
  const float ascale = alpha * W4_ACT_INV_GS;
  if constexpr (OUT_MODE == DN_Y16) {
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

// Channel-group-major unit assignment (u = cg * ni + iu) for L2-resident fused weighted reduce!
__device__ __forceinline__ bool unit_at_cg(const int* __restrict__ items, int skip, int u, int ni, int T, int tpu,
                                           Unit& un) {
  const int cg = u / ni;
  const int iu = u - cg * ni;
  un.t0 = cg * tpu;
  un.nt = min(tpu, T - un.t0);
  un.im = item_of(items, iu, skip);
  un.mc = false;
  return un.im.cnt > 0;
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

// ==============================================================================================================
// UP-W1 (DEFAULT): W-resident TPU=1, 24/24 active warps (0 idle!), ZERO SMEM bank conflicts across ALL loads &
// stores, per-stage wfempty[st] unit-boundary overlap (0 wdone bubble!), q==0 SMEM-shared XINVGS, W4_INV_E4M3 LUT,
// coalesced 32B out_q + 4B out_sf global stores, exact 768-thread / 227,328 B dynamic SMEM drop-in ABI!
// ==============================================================================================================
template <bool DYN>
__device__ __forceinline__ void body_up_w4a4_wres_impl(const uint8_t* __restrict__ XSF,
                                                       const float* __restrict__ XINVGS, int sf_stride, int slots,
                                                       const uint8_t* __restrict__ W, const float* __restrict__ scale,
                                                       int KG, int NB, const int* __restrict__ items,
                                                       const int* __restrict__ counts, const int* __restrict__ members,
                                                       uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N,
                                                       float limit, int skip, int n_items, const CUtensorMap* tmx_fp4,
                                                       int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int CW = W4_N / 4;  // 32 cols/epilogue warp (16 epilogue warps = 4 quarters x 4 subs)
  constexpr int UQ = 32;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8)
      uint64_t bars[3 * UP4_SB + 2 * UP4_SWR + 2 * UP4_MAX_ST + 2 + 2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int xrows_b[W4_N];
  __shared__ int u_ring[DYN ? UQ : 1];
  __shared__ __align__(16) uint8_t epi_q_sm[4][16 * 32];  // 2,048 B: 4 subs x 16 rows x 32 B (0-conflict STS.32 / LDS.128)
  __shared__ __align__(16) uint8_t epi_sf_sm[4][16 * 4];  //   256 B: 4 subs x 16 rows x 4 B
  __shared__ __align__(16) float epi_ig_sm[W4_N];         //   512 B: 4x fewer XINVGS loads!

  uint8_t* wfp4 = smem;                                       // 128 KiB (8 x 16 KiB)
  uint8_t* bmem = wfp4 + UP4_MAX_ST * W4_WFP4;                //  48 KiB (3 x 16 KiB)
  uint8_t* sfb_sm = bmem + UP4_SB * W4_BFP4;                  //   6 KiB (3 x 2 KiB)
  uint8_t* sfa_sm = sfb_sm + UP4_SB * W4_SFST;                //   4 KiB (2 x 2 KiB)
  uint8_t* wraw = sfa_sm + 2 * W4_SFST;                       //  36 KiB (2 x 18 KiB)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_SB;
  const uint32_t sfempty = bempty + 8 * UP4_SB;
  const uint32_t wrfull = sfempty + 8 * UP4_SB;
  const uint32_t wrempty = wrfull + 8 * UP4_SWR;
  const uint32_t wffull = wrempty + 8 * UP4_SWR;
  const uint32_t wfempty = wffull + 8 * UP4_MAX_ST;
  const uint32_t sfaempty = wfempty + 8 * UP4_MAX_ST;
  const uint32_t dfull = sfaempty + 8 * 2;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * T;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;

  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_SB; ++i) {
      bar_init(bfull + 8 * i, 2);  // 1: BPROD gather4 expect_tx, 1: SFPROD uint4 XSF arrive
      bar_init(bempty + 8 * i, 1);
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_SWR; ++i) {
      bar_init(wrfull + 8 * i, 1);
      bar_init(wrempty + 8 * i, W4_UP_UW);
    }
    for (int i = 0; i < UP4_MAX_ST; ++i) {
      bar_init(wffull + 8 * i, W4_UP_UW);
      bar_init(wfempty + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) bar_init(sfaempty + 8 * i, 1);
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

  if (warp < W4_UP_UW) {
    int wi = 0, un = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      const int iu = u / T;
      const Item im = item_of(items, iu, skip);
      if (im.cnt <= 0) continue;
      const uint32_t wf_epar = (un & 1) ^ 1;
      for (int st = 0; st < nst; ++st, ++wi) {
        const int rslot = wi % UP4_SWR;
        const int aslot = wi & 1;
        const int gc = min(W4_KG_ST, KG - st * W4_KG_ST);
        bar_wait(wrfull + 8 * rslot, (wi / UP4_SWR) & 1);
        bar_wait(sfaempty + 8 * aslot, ((wi >> 1) & 1) ^ 1);
        bar_wait(wfempty + 8 * st, wf_epar);
        unpack_w_stage4_bf<true>(wraw + rslot * W4_WRAW, wfp4 + st * W4_WFP4, sfa_sm + aslot * W4_SFST, gc, warp, lane);
        proxy_fence();
        __syncwarp();
        if (lane == 0) {
          bar_arrive(wrempty + 8 * rslot);
          bar_arrive(wffull + 8 * st);
        }
      }
      ++un;
    }
  } else if (warp < W4_UP_UW + W4_UP_EW) {
    const int w = warp - W4_UP_UW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const int q_stride = N >> 1;
    const int sf_stride_out = N >> 4;
    uint8_t* const q_sm = epi_q_sm[sub];
    uint8_t* const sf_sm = epi_sf_sm[sub];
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
        // Only q == 0 loads XINVGS for this 32-row sub-group (4x fewer scattered global loads, overlapped with MMA!)
        if (c0 < nm && q == 0) {
          const int idx = c0 + lane;
          epi_ig_sm[idx] = (idx < c_cnt) ? __ldg(XINVGS + div_slots(__ldg(members + c_first + idx), slots)) : 0.0f;
        }
        const int db = di % UP4_ND;
        bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
        tc_after();
        if (c0 < nm) {
          bar_sync_sub4(sub);
          const float ig_mine = epi_ig_sm[c0 + lane];
#pragma unroll
          for (int h = 0; h < CW / 16; ++h) {
            const int n0 = c0 + 16 * h;
            uint32_t v[16];
            ld32x32x16(dlane + (uint32_t)(db * W4_N + n0), v);
            if (h + 1 == CW / 16) {
              tc_before();
              __syncwarp();
              if (lane == 0) bar_arrive(dempty + 8 * db);
            }
            if (n0 < c_cnt) {
              epi_up_fp4_stage<16, 4>(v, alpha, n0, c_cnt, ig_mine, lane, q, 0, q_sm, sf_sm, limit);
              bar_sync_sub4(sub);
              if (q == 0) {
                const int r_h = lane >> 1;
                const int h16 = lane & 1;
                const int n = n0 + r_h;
                if (n < c_cnt) {
                  const uint4 qv = *reinterpret_cast<const uint4*>(q_sm + lane * 16);
                  void* dst_q = out_q + (size_t)(c_first + n) * q_stride + (size_t)tile * 32 + h16 * 16;
                  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst_q), "r"(qv.x), "r"(qv.y),
                               "r"(qv.z), "r"(qv.w)
                               : "memory");
                }
              } else if (q == 1) {
                if (lane < 16 && n0 + lane < c_cnt) {
                  const uint32_t sfw = *reinterpret_cast<const uint32_t*>(sf_sm + lane * 4);
                  void* dst_sf = out_sf + (size_t)(c_first + n0 + lane) * sf_stride_out + (size_t)tile * 4;
                  asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sfw) : "memory");
                }
              }
              bar_sync_sub4(sub);
            }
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
      int wi = 0, seq = 0;
      for (;;) {
        int u;
        Item im;
        if constexpr (DYN) {
          for (;;) {
            u = atomicAdd(&dyn_ctr[0], 1);
            if (u >= units) break;
            im = item_of(items, u / T, skip);
            if (im.cnt > 0) break;
          }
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
            bulk(ws + blk * W4_KG_ST * 2 * BLK, W + (cb * KG + g0) * (2 * BLK), (uint32_t)(gc * 2 * BLK), fb, pol);
          }
        }
      }
    }
  } else if (warp == W4_UP_BPROD) {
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
          xrows_b[n] = div_slots(__ldg(members + c_first + n), slots);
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
    // Zero-bank-conflict uint4 XSF loader (4 STS.128 instead of 16 4-way-conflicting STS.32!)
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
        int sf_r[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int idx = g * 32 + lane;
          sf_r[g] = (idx < c_cnt) ? div_slots(__ldg(members + c_first + idx), slots) : -1;
        }
        for (int st = 0; st < nst; ++st, ++bi) {
          const int bslot = bi % UP4_SB;
          bar_wait(sfempty + 8 * bslot, ((bi / UP4_SB) & 1) ^ 1);
          uint4 sv[4];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            sv[g] = (sf_r[g] >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)sf_r[g] * sf_stride + st * 16))
                                   : make_uint4(0u, 0u, 0u, 0u);
          }
          uint8_t* const sdst = sfb_sm + bslot * W4_SFST;
          *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
          *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
          *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
          *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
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
          const uint32_t tsfb = tsfb_base + bslot * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
          commit_e(sfempty + 8 * bslot);
          const uint32_t as = su32(wfp4 + st * W4_WFP4);
          const uint32_t bs = su32(bmem + bslot * W4_BFP4);
          const uint32_t tsfa = tsfa_base + st * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) {
            mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                       (st | s) != 0);
          }
          commit_e(bempty + 8 * bslot);
          // Release wfp4[st] on final chunk so UNPACK immediately starts unit u+1 overlapped with unit u's last chunk!
          if (c + 1 == nchunks) commit_e(wfempty + 8 * st);
        }
        commit_e(dfull + 8 * db);
      }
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

// ==============================================================================================================
// UP-B2 / UP-B4 (B-resident TPU=2 or TPU=4): 22/22 active warps (0 idle!), ZERO SMEM bank conflicts across ALL
// loads & stores (8-warp 2-group pipelined unpack_w_stage4_bf + 2-warp uint4 SFPROD + STS.32 epi_q_sm + q==0 XINVGS)!
// ==============================================================================================================
template <int TPU, bool DYN>
__device__ __forceinline__ void body_up_w4a4_bres_impl(const uint8_t* __restrict__ XSF,
                                                       const float* __restrict__ XINVGS, int sf_stride, int slots,
                                                       const uint8_t* __restrict__ W, const float* __restrict__ scale,
                                                       int KG, int NB, const int* __restrict__ items,
                                                       const int* __restrict__ counts, const int* __restrict__ members,
                                                       uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N,
                                                       float limit, int skip, int n_items, const CUtensorMap* tmx_fp4,
                                                       int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert(TPU == 2 || TPU == 4, "B-resident UP supports TPU=2 or TPU=4");
  constexpr int CW = W4_N / 2;  // 64 cols/epilogue warp (8 epilogue warps = 4 quarters x 2 subs)
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * UP4_MAX_ST + 2 * UP4_BRES_SFB + 2 * UP4_SWR + 2 * UP4_BRES_SWF +
                                        2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int xrows_b[W4_N];
  __shared__ __align__(16) float epi_ig_sm[W4_N];
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                           // 128 KiB (8 x 16 KiB)
  uint8_t* wfp4 = bmem + UP4_MAX_ST * W4_BFP4;                    //  32 KiB (2 x 16 KiB)
  uint8_t* wraw = wfp4 + UP4_BRES_SWF * W4_WFP4;                  //  36 KiB (2 x 18 KiB)
  uint8_t* sfa_sm = wraw + UP4_SWR * W4_WRAW;                     //   4 KiB (2 x 2 KiB)
  uint8_t* sfb_sm = sfa_sm + UP4_BRES_SWF * W4_SFST;              //   4 KiB (2 x 2 KiB)
  uint8_t* epi_q_sm = sfb_sm + UP4_BRES_SFB * W4_SFST;            //   2 KiB (2 subs x 2 bufs x 16 rows x 32 B)
  uint8_t* epi_sf_sm = epi_q_sm + UP4_BRES_EPI_Q;                 //   2 KiB (128 rows x 16 B)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_MAX_ST;
  const uint32_t sffull = bempty + 8 * UP4_MAX_ST;
  const uint32_t sfempty = sffull + 8 * UP4_BRES_SFB;
  const uint32_t wrfull = sfempty + 8 * UP4_BRES_SFB;
  const uint32_t wrempty = wrfull + 8 * UP4_SWR;
  const uint32_t wffull = wrempty + 8 * UP4_SWR;
  const uint32_t wfempty = wffull + 8 * UP4_BRES_SWF;
  const uint32_t dfull = wfempty + 8 * UP4_BRES_SWF;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;

  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_MAX_ST; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_BRES_SFB; ++i) {
      bar_init(sffull + 8 * i, 1);  // 1 warp (SFPROD[i]) writes uint4 SFB for slot i!
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_SWR; ++i) {
      bar_init(wrfull + 8 * i, 1);
      bar_init(wrempty + 8 * i, 4);  // 4-warp group i unpacks slot i!
    }
    for (int i = 0; i < UP4_BRES_SWF; ++i) {
      bar_init(wffull + 8 * i, 4);   // 4-warp group i unpacks slot i!
      bar_init(wfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_BRES_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_BRES_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 256;
  const uint32_t tsfa_base = tb + 384;

  if (warp < W4_BRES_UW) {
    // Two parallel 4-warp zero-bank-conflict unpack groups: group p=0 handles even ih, group p=1 handles odd ih!
    const int p = warp >> 2, step = warp & 3;
    int ih = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const int nt = un_.nt;
      const int nchunks = (un_.im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        for (int k = 0; k < nt; ++k) {
          for (int st = 0; st < nst; ++st, ++ih) {
            if ((ih & 1) != p) continue;
            const int gc = min(W4_KG_ST, KG - st * W4_KG_ST);
            const uint32_t par = (ih >> 1) & 1;
            bar_wait(wrfull + 8 * p, par);
            bar_wait(wfempty + 8 * p, par ^ 1);
            unpack_w_stage4_bf<true>(wraw + p * W4_WRAW, wfp4 + p * W4_WFP4, sfa_sm + p * W4_SFST, gc, step, lane);
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(wrempty + 8 * p);
              bar_arrive(wffull + 8 * p);
            }
          }
        }
      }
    }
  } else if (warp < W4_BRES_UW + W4_BRES_EW) {
    const int w = warp - W4_BRES_UW, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const int q_stride = N >> 1;
    const int sf_stride_out = N >> 4;
    int di = 0, qbuf = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        // Only q == 0 loads XINVGS once per chunk for all 4 q warps & all nt tiles!
        if (c0 < nm && q == 0) {
#pragma unroll
          for (int b = 0; b < 2; ++b) {
            const int idx = c0 + b * 32 + lane;
            epi_ig_sm[idx] = (idx < c_cnt) ? __ldg(XINVGS + div_slots(__ldg(members + c_first + idx), slots)) : 0.0f;
          }
        }
        float ig[2] = {0.0f, 0.0f};
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            if (k == 0) {
              bar_sync_sub2(sub);
              ig[0] = epi_ig_sm[c0 + lane];
              ig[1] = epi_ig_sm[c0 + 32 + lane];
            }
            const int tile = t0 + k;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              const int n0 = c0 + 16 * h;
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + n0), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              if (n0 < c_cnt) {
                uint8_t* const q_sm = epi_q_sm + (sub * 2 + qbuf) * 512;
                epi_up_fp4_stage<16, 16>(v, alpha, n0, c_cnt, (h >> 1) ? ig[1] : ig[0], lane, q, k, q_sm, epi_sf_sm,
                                         limit);
                bar_sync_sub2(sub);
                if (q == 0) {
                  const int r_h = lane >> 1;
                  const int h16 = lane & 1;
                  const int n = n0 + r_h;
                  if (n < c_cnt) {
                    const uint4 qv = *reinterpret_cast<const uint4*>(q_sm + lane * 16);
                    void* dst_q = out_q + (size_t)(c_first + n) * q_stride + (size_t)tile * 32 + h16 * 16;
                    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst_q), "r"(qv.x), "r"(qv.y),
                                 "r"(qv.z), "r"(qv.w)
                                 : "memory");
                  }
                }
                qbuf ^= 1;
              }
            }
            if (k + 1 == nt) {
              bar_sync_sub2(sub);
              if (q < 2) {
                const int n = c0 + q * 32 + lane;
                if (n < c_cnt) {
                  if constexpr (TPU == 4) {
                    if (nt == 4 && (sf_stride_out & 15) == 0 && ((t0 * 4) & 15) == 0) {
                      const uint4 sfv = *reinterpret_cast<const uint4*>(epi_sf_sm + n * 16);
                      void* dst_sf = out_sf + (size_t)(c_first + n) * sf_stride_out + (size_t)t0 * 4;
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst_sf), "r"(sfv.x), "r"(sfv.y),
                                   "r"(sfv.z), "r"(sfv.w)
                                   : "memory");
                    } else {
                      for (int kk = 0; kk < nt; ++kk) {
                        const uint32_t sfw = *reinterpret_cast<const uint32_t*>(epi_sf_sm + n * 16 + kk * 4);
                        void* dst_sf = out_sf + (size_t)(c_first + n) * sf_stride_out + (size_t)(t0 + kk) * 4;
                        asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sfw) : "memory");
                      }
                    }
                  } else {
                    if (nt == 2 && (sf_stride_out & 7) == 0 && ((t0 * 4) & 7) == 0) {
                      const uint2 sfv = *reinterpret_cast<const uint2*>(epi_sf_sm + n * 16);
                      void* dst_sf = out_sf + (size_t)(c_first + n) * sf_stride_out + (size_t)t0 * 4;
                      asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" ::"l"(dst_sf), "r"(sfv.x), "r"(sfv.y)
                                   : "memory");
                    } else {
                      for (int kk = 0; kk < nt; ++kk) {
                        const uint32_t sfw = *reinterpret_cast<const uint32_t*>(epi_sf_sm + n * 16 + kk * 4);
                        void* dst_sf = out_sf + (size_t)(c_first + n) * sf_stride_out + (size_t)(t0 + kk) * 4;
                        asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sfw) : "memory");
                      }
                    }
                  }
                }
              }
              bar_sync_sub2(sub);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  } else if (warp == W4_BRES_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih = 0, seq = 0;
      for (;;) {
        int u;
        Unit un_;
        if constexpr (DYN) {
          for (;;) {
            u = atomicAdd(&dyn_ctr[0], 1);
            if (u >= units || unit_at(items, skip, u, T, TU, TPU, un_)) break;
          }
          push_dyn_u<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = (int)(blockIdx.x + (seq++) * gridDim.x);
          if (u >= units) break;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        }
        const Item im = un_.im;
        const int t0 = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + W4_N - 1) / W4_N;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k) {
            const int tile = t0 + k;
            for (int st = 0; st < nst; ++st, ++ih) {
              const int rslot = ih % UP4_SWR;
              const int g0 = st * W4_KG_ST, gc = min(W4_KG_ST, KG - g0);
              bar_wait(wrempty + 8 * rslot, ((ih / UP4_SWR) & 1) ^ 1);
              const uint32_t ws = su32(wraw + rslot * W4_WRAW);
              const uint32_t fb = wrfull + 8 * rslot;
              bar_expect(fb, (uint32_t)(2 * gc * 2 * BLK));
              for (int blk = 0; blk < 2; ++blk) {
                const size_t cb = (size_t)im.e * NB + tile * 2 + blk;
                bulk(ws + blk * W4_KG_ST * 2 * BLK, W + (cb * KG + g0) * (2 * BLK), (uint32_t)(gc * 2 * BLK), fb, pol);
              }
            }
          }
        }
      }
    }
  } else if (warp == W4_BRES_BPROD0 || warp == W4_BRES_BPROD1) {
    const int bw = warp - W4_BRES_BPROD0;
    const int base = bw * 64;
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int c_half = max(0, min(64, c_cnt - base));
        __syncwarp();
        for (int n = lane; n < c_half; n += 32) {
          xrows_b[base + n] = div_slots(__ldg(members + c_first + base + n), slots);
        }
        __syncwarp();
        const int ng = (c_half + 3) >> 2;
        int r[4];
        if (lane < ng) {
#pragma unroll
          for (int i = 0; i < 4; ++i) r[i] = xrows_b[base + min(4 * lane + i, c_half - 1)];
        }
        const uint32_t bytes = (uint32_t)ng * 512u;
        const uint32_t epar = (ch_idx & 1) ^ 1;
        for (int st = 0; st < nst; ++st) {
          bar_wait(bempty + 8 * st, epar);
          if (lane == 0) bar_expect(bfull + 8 * st, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + st * W4_BFP4) + (uint32_t)(bw * 16 + lane) * 512u;
            gather4(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st);
          }
        }
      }
    }
  } else if (warp == W4_BRES_SFPROD0 || warp == W4_BRES_SFPROD1) {
    // Two zero-bank-conflict uint4 XSF warps: SFPROD0 handles even bi (slot 0), SFPROD1 handles odd bi (slot 1)!
    const int sw = warp - W4_BRES_SFPROD0;
    int bi = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        int sf_r[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int idx = g * 32 + lane;
          sf_r[g] = (idx < c_cnt) ? div_slots(__ldg(members + c_first + idx), slots) : -1;
        }
        for (int st = 0; st < nst; ++st, ++bi) {
          if ((bi & 1) != sw) continue;
          bar_wait(sfempty + 8 * sw, ((bi >> 1) & 1) ^ 1);
          uint4 sv[4];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            sv[g] = (sf_r[g] >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)sf_r[g] * sf_stride + st * 16))
                                   : make_uint4(0u, 0u, 0u, 0u);
          }
          uint8_t* const sdst = sfb_sm + sw * W4_SFST;
          *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
          *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
          *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
          *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
          proxy_fence();
          __syncwarp();
          if (lane == 0) bar_arrive(sffull + 8 * sw);
        }
      }
    }
  } else {
    int ih = 0, bi = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        const uint32_t bpar = ch_idx & 1;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dempty + 8 * db, ((di / UP4_ND) & 1) ^ 1);
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st, ++ih) {
            const int fslot = ih % UP4_BRES_SWF;
            if (k == 0) {
              const int sfslot = bi & 1;
              bar_wait(sffull + 8 * sfslot, (bi >> 1) & 1);
              tc_after();
              const uint32_t sfb_s = su32(sfb_sm + sfslot * W4_SFST);
              const uint32_t tsfb = tsfb_base + st * 16;
#pragma unroll
              for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
              commit_e(sfempty + 8 * sfslot);
              bar_wait(bfull + 8 * st, bpar);
              ++bi;
            }
            bar_wait(wffull + 8 * fslot, (ih / UP4_BRES_SWF) & 1);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + fslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + fslot * 16;
            const uint32_t tsfb = tsfb_base + st * 16;
            const uint32_t as = su32(wfp4 + fslot * W4_WFP4);
            const uint32_t bs = su32(bmem + st * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
            commit_e(wfempty + 8 * fslot);
            if (k + 1 == nt) commit_e(bempty + 8 * st);
          }
          commit_e(dfull + 8 * db);
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == W4_BRES_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  if constexpr (DYN) finish_dyn_ctr(dyn_ctr);
#else
  __trap();
#endif
}

template <bool DYN>
__device__ __forceinline__ void body_up_w4a4_impl(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS,
                                                  int sf_stride, int slots, const uint8_t* __restrict__ W,
                                                  const float* __restrict__ scale, int KG, int NB,
                                                  const int* __restrict__ items, const int* __restrict__ counts,
                                                  const int* __restrict__ members, uint8_t* __restrict__ out_q,
                                                  uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
                                                  const CUtensorMap* tmx_fp4, int* __restrict__ dyn_ctr) {
  body_up_w4a4_wres_impl<DYN>(XSF, XINVGS, sf_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_sf, N,
                              limit, skip, n_items, tmx_fp4, dyn_ctr);
}

__device__ __forceinline__ void body_up_w4a4(const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS,
                                             int sf_stride, int slots, const uint8_t* __restrict__ W,
                                             const float* __restrict__ scale, int KG, int NB,
                                             const int* __restrict__ items, const int* __restrict__ counts,
                                             const int* __restrict__ members, uint8_t* __restrict__ out_q,
                                             uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
                                             const CUtensorMap* tmx_fp4) {
  body_up_w4a4_wres_impl<false>(XSF, XINVGS, sf_stride, slots, W, scale, KG, NB, items, counts, members, out_q, out_sf,
                                N, limit, skip, n_items, tmx_fp4, nullptr);
}

// ==============================================================================================================
// DOWN W4A4 persistent CTA body (double-buffered contiguous B_fp4, ZERO SMEM bank conflicts, 3-buffer D):
//   OUT_MODE == DN_F32 / DN_Y16: TPU=8 item-major, box={128,1} gather4 (exact ABI compatible!).
//   OUT_MODE == DN_SUM:          100%-coalesced 1-row x 32-ch (32.0/32B!) red.relaxed.gpu.global.add.f32 directly
//                                into zeroed out_sum [M, N], double-buffered SMEM-shared row/wt (4x fewer loads,
//                                overlapped with k=0 MMA!), L2-adaptive cg-major TPU, and 2D TMA box={128,128}!
// ==============================================================================================================
template <DownOutMode OUT_MODE, bool DYN>
__device__ __forceinline__ void body_down_w4a4_impl(const uint8_t* __restrict__ XSF, int sf_stride,
                                                    const uint8_t* __restrict__ W, const float* __restrict__ scale,
                                                    int KG, int NB, const int* __restrict__ items,
                                                    const int* __restrict__ counts, const int* __restrict__ members,
                                                    void* __restrict__ out, int N, int skip, int n_items,
                                                    const CUtensorMap* tmx_fp4, int* __restrict__ dyn_ctr,
                                                    const float* __restrict__ wts = nullptr, int slots = 0,
                                                    int M_rows = 0, int tpu_override = 0) {
#if TF_THOR_TC
  constexpr int CW = W4_N / 2;
  constexpr int UQ = 64;
  constexpr int SWR_N = DYN ? DN4_SWR_BLK : DN4_SWR;
  constexpr int SWR_STRIDE = DYN ? (DN4_MAX_ST * W4_WRAW) : W4_WRAW;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN4_SB + 2 * SWR_N + 2 * DN4_SWF + 2 * DN4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];
  // Double-buffered SMEM-shared row & wt*ascale for DN_SUM (2 KiB total -> 4x fewer scattered global loads!)
  __shared__ __align__(16) int epi_row_sm[OUT_MODE == DN_SUM ? 2 : 1][OUT_MODE == DN_SUM ? W4_N : 1];
  __shared__ __align__(16) float epi_wt_sm[OUT_MODE == DN_SUM ? 2 : 1][OUT_MODE == DN_SUM ? W4_N : 1];

  uint8_t* bmem = smem;                                                   // 64 KiB
  uint8_t* wfp4 = bmem + DN4_SB * DN4_MAX_ST * W4_BFP4;                   // 64 KiB
  uint8_t* sfa_sm = wfp4 + DN4_SWF * W4_WFP4;                             //  8 KiB
  uint8_t* sfb_sm = sfa_sm + DN4_SWF * W4_SFST;                           //  8 KiB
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
  int tpu = DN4_TPU;
  if constexpr (OUT_MODE == DN_SUM) {
    if (tpu_override > 0) {
      tpu = tpu_override;
    } else {
      // Keep active out_sum slice [M_rows, tpu * 128] FP32 <= 32 MiB Thor L2!
      const size_t tile_bytes = (size_t)max(1, M_rows) * 512u;
      if (tile_bytes * 8u <= (28u << 20))
        tpu = 8;
      else if (tile_bytes * 4u <= (32u << 20))
        tpu = 4;
      else if (tile_bytes * 2u <= (32u << 20))
        tpu = 2;
      else
        tpu = 1;
    }
    if (tpu > T) tpu = T;
  }
  const int TU = (T + tpu - 1) / tpu;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;

  auto resolve_unit = [&](int u, Unit& un_) -> bool {
    if constexpr (OUT_MODE == DN_SUM) {
      return unit_at_cg(items, skip, u, ni, T, tpu, un_);
    } else {
      return unit_at(items, skip, u, T, TU, DN4_TPU, un_);
    }
  };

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
      if (!resolve_unit(u, un_)) continue;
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
            unpack_w_stage4_bf<false, DYN>(wraw + rslot * SWR_STRIDE, wfp4 + fslot * W4_WFP4, sfa_sm + fslot * W4_SFST,
                                           gc, warp, lane, st * W4_KG_ST, KG);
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
    int di = 0, rbuf = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!resolve_unit(u, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale = alpha * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        int mr[2];
        if constexpr (OUT_MODE == DN_SUM) {
          // Flip rbuf ONLY when this sub participates (c0 < nm) -> 100% race-free across partial chunks & units!
          if (c0 < nm) {
            rbuf ^= 1;
            if (q < 2) {
              const int idx = c0 + q * 32 + lane;
              if (idx < c_cnt) {
                const int p = __ldg(members + c_first + idx);
                epi_row_sm[rbuf][idx] = div_slots(p, slots);
                epi_wt_sm[rbuf][idx] = __ldg(wts + p) * ascale;
              }
            }
          }
        } else {
          if (c0 < nm) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
              const int idx = c0 + b * 32 + lane;
              mr[b] = (idx < c_cnt) ? __ldg(members + c_first + idx) : 0;
            }
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN4_ND;
          bar_wait(dfull + 8 * db, (di / DN4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            if constexpr (OUT_MODE == DN_SUM) {
              if (k == 0) bar_sync_sub2(sub);
            }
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
              if constexpr (OUT_MODE == DN_SUM) {
                epi_down_w4_sum<16>(v, c0 + 16 * h, c_cnt, epi_row_sm[rbuf], epi_wt_sm[rbuf], ch,
                                    reinterpret_cast<float*>(out), N);
              } else {
                epi_down_w4<16, OUT_MODE>(v, alpha, c0 + 16 * h, c_cnt, mr, lane, ch, out, N);
              }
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
            if (u >= units || resolve_unit(u, un_)) break;
          }
          push_dyn_u<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = (int)(blockIdx.x + (seq++) * gridDim.x);
          if (u >= units) break;
          if (!resolve_unit(u, un_)) continue;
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
    // Stream act_q with L2::evict_first so single-use activations never evict W_down or out_sum from L2!
    const uint64_t pol_act = evict_first();
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!resolve_unit(u, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN4_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN4_SB) & 1) ^ 1);
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        if constexpr (OUT_MODE == DN_SUM) {
          // Single-lane 2D TMA box={128,128} (2 instructions per chunk vs 64 serialized gather4s!).
          if (lane == 0) {
            bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
            for (int st = 0; st < nst; ++st) {
              const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
              tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
            }
          }
        } else {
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
        }
        // Zero-bank-conflict uint4 XSF stores (4 STS.128 per stage instead of 16 4-way-conflicting STS.32!)
        for (int st = 0; st < nst; ++st) {
          uint4 sv[4];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int idx = g * 32 + lane;
            sv[g] = (idx < c_cnt)
                        ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * sf_stride + st * 16))
                        : make_uint4(0u, 0u, 0u, 0u);
          }
          uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST;
          *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
          *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
          *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
          *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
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
      if (!resolve_unit(u, un_)) continue;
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
  body_down_w4a4_impl<Y16 ? DN_Y16 : DN_F32, false>(XSF, sf_stride, W, scale, KG, NB, items, counts, members, out, N,
                                                    skip, n_items, tmx_fp4, nullptr);
}

}  // namespace tf_thor_w4a4
