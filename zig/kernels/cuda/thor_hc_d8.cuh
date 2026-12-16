// Thor (sm_110a) 35B (D = 2048, S = 4, W = 8192, LOW = 256) fused prompt hyper-connection read-out on tcgen05
// (supporting both exact BF16 and OCP MXFP8 gs=32 weights) + 128-bit vectorized bit-exact write-backs.
// Included in place by thor_hc.cu (one fatbin image).
#pragma once

#include "common/rht4_epi.cuh"
#include <cuda_fp16.h>

namespace th_d8 {
using th::bsig;
using th::hi;
using th::idesc_bf16;
using th::kdesc;
using th::lo;
using th::nrm;
using th::off;
using th::pack;
using th::su32;
using tf_glue::rbf;
using tf_glue::tf_sigmoid;
using tf_glue::tf_silu;
#if TF_TH_TC
using th::bar_arrive;
using th::bar_expect;
using th::bar_init;
using th::bar_wait;
using th::bulk_g2s;
using th::commit_e;
using th::ld16;
using th::ld32;
using th::st32;
using th::mma_s;
using th::proxy_fence;
using th::tc_after;
using th::tc_before;
using th::tm_alloc;
using th::tm_dealloc;
using th::tma2d;
#endif

#if TF_TH_TC
template <bool BAR_TICKS>
__device__ __forceinline__ void bar_wait_t(uint32_t b, uint32_t parity) {
  if constexpr (BAR_TICKS) {
    uint32_t ok;
    do {
      asm volatile(
          "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, 10000000;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
          : "=r"(ok)
          : "r"(b), "r"(parity)
          : "memory");
    } while (!ok);
  } else {
    bar_wait(b, parity);
  }
}

__device__ __forceinline__ void st16(uint32_t t, const uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16};\n"
      :: "r"(t),
         "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]),
         "r"(v[8]), "r"(v[9]), "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15])
      : "memory");
}

__device__ __forceinline__ void tm_st_wait() {
  asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory");
}

#endif

// Thor V19 fast BF16-safe sigmoid (exhaustively verified on sm_110a: 0/65,536 BF16 bit-diffs vs baseline, -23 ms @ 32K, +0.00000000 dNLL!):
//   0: baseline (__expf + __fdividef, 12 SASS ops/elem)
//   1: 4-instruction pure PTX ex2.approx.ftz.f32 + rcp.approx.ftz.f32 (deletes 8 redundant guard ops/elem; 0/65,536 bit-diffs!)
template <int FAST_SIG>
__device__ __forceinline__ float fast_sigmoid_v19(float x) {
  if constexpr (FAST_SIG == 0) {
    return __fdividef(1.0f, __fadd_rn(1.0f, __expf(-x)));
  } else {
#if TF_TH_TC
    const float t = __fmul_rn(x, -1.4426950408889634f);
    float e, r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    const float d = __fadd_rn(1.0f, e);
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
#else
    return __fdividef(1.0f, __fadd_rn(1.0f, __expf(-x)));
#endif
  }
}

constexpr int D = 2048, S = 4, W = S * D, LOW = 256, NC = D / 256;
constexpr int BM = 128, BK = 64, NKB = W / BK, PERS = D / BK;  // 128 K blocks, 32 a stream
constexpr int TN0 = 256, TN1 = 16;                             // single CTA computes all 256 ACT + 4 INJ (padded to 16)
constexpr int D_B0_BYTES = TN0 * BK * 2;                       // 32,768 bytes
constexpr int D_B1_BYTES = TN1 * BK * 2;                       // 2,048 bytes
constexpr int D_TILE = D_B0_BYTES + D_B1_BYTES;                // 34,816 bytes (2,176 uint4s) per K block
constexpr int D_RAW = 0, D_A = BM * BK * 2, D_B0 = D_A + BM * BK * 2, D_B1 = D_B0 + D_B0_BYTES;
constexpr int D_STG = D_B1 + D_B1_BYTES;                       // 67,584 bytes (66 KiB, 1,024-byte aligned)
constexpr int D_STAGES = 3, D_SC = D_STAGES * D_STG;
constexpr int SC_BLK = BK * 4;                                 // 256 bytes of FP32 norm scales per K block
constexpr int D_BAR = D_SC + D_STAGES * SC_BLK;
constexpr int D_SMEM = D_BAR + 10 * 8 + 8;                     // 9 stage + 1 accf barriers + TMEM slot = 203,608 bytes
constexpr int D_THREADS = 448;                                 // sum 0-3, norm 4-11, load 12, MMA 13
static_assert(D_STG % 1024 == 0, "d8 stage raw h box at a 1,024-byte boundary");
static_assert(D_SMEM + 1024 <= 227 * 1024, "one d8 down CTA per SM");

// 2-CTA-per-row-tile BF16 down geometry (1280-row L2-pinned strip = 10 row tiles x 2 CTAs = 20 CTAs = 100% Thor SM util!)
constexpr int S2_TN0 = 128, S2_TN1 = 16;
constexpr int S2_B0_BYTES = S2_TN0 * BK * 2;                   // 16,384 bytes
constexpr int S2_B1_BYTES = S2_TN1 * BK * 2;                   // 2,048 bytes
constexpr int S2_RAW = 0, S2_A = BM * BK * 2, S2_B0 = S2_A + BM * BK * 2, S2_B1 = S2_B0 + S2_B0_BYTES;
constexpr int S2_STG = S2_B1 + S2_B1_BYTES;                    // 51,200 bytes (50 KiB, 1,024-byte aligned)
constexpr int S2_STAGES = 4, S2_SC = S2_STAGES * S2_STG;
constexpr int S2_BAR = S2_SC + S2_STAGES * SC_BLK;
constexpr int S2_SMEM = S2_BAR + 13 * 8 + 8;                   // 12 stage + 1 accf barriers + TMEM slot = 205,936 bytes
static_assert(S2_STG % 1024 == 0, "d8 s2 stage raw h box at a 1,024-byte boundary");
static_assert(S2_SMEM + 1024 <= 227 * 1024, "one d8 s2 down CTA per SM");

// 2-CTA-per-row-tile MXFP8 (516 TF kind::mxf8f6f4.block_scale) down geometry (4 stages, 2.50 MiB cached weight!)
constexpr int M8_B0_BYTES = S2_TN0 * BK;                       // 8,192 bytes (128 x 64 E4M3)
constexpr int M8_B1_BYTES = S2_TN1 * BK;                       // 1,024 bytes (16 x 64 E4M3)
constexpr int M8_SF_BYTES = 512;                               // 1 SfAtom (128 x 4 UE8M0)
constexpr int M8_TILE = M8_B0_BYTES + M8_B1_BYTES + 2 * M8_SF_BYTES;  // 10,240 bytes per (kb, ct)
constexpr int M8_RAW = 0;                                      // 16,384 bytes (128 x 64 BF16 TMA box)
constexpr int M8_A = BM * BK * 2;                              // 8,192 bytes (128 x 64 E4M3)
constexpr int M8_SFA = M8_A + BM * BK;                         // 512 bytes (1 SfAtom)
constexpr int M8_B = M8_SFA + M8_SF_BYTES;                     // 10,240 bytes (B0 | B1 | SFB0 | SFB1)
constexpr int M8_STG = (M8_B + M8_TILE + 1023) & ~1023;        // 35,840 bytes (35 KiB, 1,024-byte aligned)
constexpr int M8_STAGES = 4, M8_SC = M8_STAGES * M8_STG;
constexpr int M8_BAR = M8_SC + M8_STAGES * SC_BLK;
constexpr int M8_SMEM = M8_BAR + 13 * 8 + 8;                   // 144,496 bytes (141.1 KiB)
static_assert(M8_STG % 1024 == 0, "d8 m8 stage raw h box at a 1,024-byte boundary");
static_assert(M8_SMEM + 1024 <= 227 * 1024, "one d8 m8 down CTA per SM");

// 1-CTA full-width (256 + 16 cols) MXFP8 down geometry (reads H and normalizes ONCE per row tile, 4 stages = 181 KiB!)
constexpr int M1_RAW = 0;                                      // 16,384 bytes (128 x 64 BF16 TMA box)
constexpr int M1_A = BM * BK * 2;                              // 8,192 bytes (128 x 64 E4M3)
constexpr int M1_SFA = M1_A + BM * BK;                         // 512 bytes (1 SfAtom)
constexpr int M1_B = M1_SFA + M8_SF_BYTES;                     // 20,480 bytes (2 x M8_TILE: ct=0 | ct=1 contiguous!)
constexpr int M1_STG = (M1_B + 2 * M8_TILE + 1023) & ~1023;    // 46,080 bytes (45 KiB, 1,024-byte aligned)
constexpr int M1_STAGES = 4, M1_SC = M1_STAGES * M1_STG;
constexpr int M1_BAR = M1_SC + M1_STAGES * SC_BLK;
constexpr int M1_SMEM = M1_BAR + 13 * 8 + 8;                   // 185,456 bytes (181.1 KiB)
static_assert(M1_STG % 1024 == 0, "d8 m1 stage raw h box at a 1,024-byte boundary");
static_assert(M1_SMEM + 1024 <= 227 * 1024, "one d8 m1 down CTA per SM");

// 1-CTA-per-64-row standalone MXFP8 down geometry (BM64=64 rows, ALL 256+16 cols, 1x H reads, 1x 8-warp normalizer!).
// At S=1280: 20 CTAs = 1.0 exact Thor wave; non-transposed H[64+64zero] x W gives 0 bit diffs on BOTH ACT and INJ!
constexpr int BM64 = 64;
constexpr int M64_RAW = 0;                                     // 8,192 B (64 x 64 BF16 TMA box, 1024B aligned)
constexpr int M64_A = BM64 * BK * 2;                           // 8,192 B (128 x 64 E4M3; rows 64..127 zeroed once!)
constexpr int M64_SFA = M64_A + BM * BK;                       // 512 B (1 SfAtom; rows 64..127 set to 127u once!)
constexpr int M64_B = M64_SFA + M8_SF_BYTES;                   // 20,480 B (2 x M8_TILE: ct=0 | ct=1 contiguous!)
constexpr int M64_STG = (M64_B + 2 * M8_TILE + 1023) & ~1023;  // 37,888 B (37.0 KiB, 1024B aligned)
constexpr int M64_STAGES = 4, M64_SC = M64_STAGES * M64_STG;
constexpr int M64_BAR = M64_SC + M64_STAGES * SC_BLK;
constexpr int M64_SMEM = M64_BAR + 13 * 8 + 8;                 // 152,688 B (149.1 KiB <= 227 KiB)
constexpr int M64_THREADS = 384;                               // epilogue 0-1, 8-warp norm 2-9 (16 elem/thr), load 10, MMA 11
static_assert(M64_STG % 1024 == 0, "d8 m64 stage raw h box at a 1,024-byte boundary");
static_assert(M64_SMEM + 1024 <= 227 * 1024, "one d8 m64 down CTA per SM");

// 2-CTA N-split per 64-row MXFP8 down geometry (BM64=64 rows, N=128 cols/CTA -> 2 CTAs/SM, 256 TMEM cols!).
// Split raw_ready/b_ready barriers overlap 10 KiB W_down TMA 100% with 8-warp normalization; <=112 KiB -> 2 CTAs/SM!
constexpr int M64S2_RAW = 0;                                       // 8,192 B (64 x 64 BF16 TMA box, 1024B aligned)
constexpr int M64S2_A = BM64 * BK * 2;                             // 8,192 B (128 x 64 E4M3; rows 64..127 zeroed once!)
constexpr int M64S2_SFA = M64S2_A + BM * BK;                       // 512 B (1 SfAtom; pre-filled 127u once!)
constexpr int M64S2_B = M64S2_SFA + M8_SF_BYTES;                   // 10,240 B (1 x M8_TILE: ct=0 or ct=1)
constexpr int M64S2_STG = (M64S2_B + M8_TILE + 1023) & ~1023;      // 27,648 B (27.0 KiB, 1024B aligned)
constexpr int M64S2_STAGES = 4, M64S2_SC = M64S2_STAGES * M64S2_STG;
constexpr int M64S2_BAR = M64S2_SC + M64S2_STAGES * SC_BLK;
constexpr int M64S2_SMEM = M64S2_BAR + 17 * 8 + 8;                 // 16 stage (raw/b/aready/empty) + accf + TMEM = 111,760 B (109.1 KiB -> 2 CTAs/SM!)
static_assert(M64S2_STG % 1024 == 0, "d8 m64s2 stage raw h box at a 1,024-byte boundary");
static_assert(2 * (M64S2_SMEM + 1024) <= 228 * 1024, "two d8 m64s2 down CTAs per SM");

// 4-CTA N-split per 64-row MXFP8 down geometry (BM64=64 rows, N=64 cols/CTA -> 2 CTAs/SM, 128 TMEM cols, 93.1 KiB SMEM!).
// Reuses pre-tiled M8_TILE W_down byte-for-byte (0 extra VRAM): 32 CTAs @ S=512 (0% idle SMs), 40 CTAs @ S=640 (1.000 exact 2/SM wave!).
constexpr int S4_TN0 = 64;
constexpr int M64S4_B0_BYTES = S4_TN0 * BK;                        // 4,096 B (64 x 64 E4M3)
constexpr int M64S4_RAW = 0;                                       // 8,192 B (64 x 64 BF16 TMA box, 1024B aligned)
constexpr int M64S4_A = BM64 * BK * 2;                             // 8,192 B (128 x 64 E4M3; rows 64..127 zeroed once!)
constexpr int M64S4_SFA = M64S4_A + BM * BK;                       // 512 B (1 SfAtom; pre-filled 127u once!)
constexpr int M64S4_B0 = M64S4_SFA + M8_SF_BYTES;                  // 4,096 B (64 x 64 E4M3 slice of M8_TILE)
constexpr int M64S4_B1 = M64S4_B0 + M64S4_B0_BYTES;                // 1,024 B (16 x 64 E4M3 INJ slice, ct==3 only)
constexpr int M64S4_SFB0 = M64S4_B1 + M8_B1_BYTES;                 // 512 B (1 SfAtom for B0; shifted for ct_sub==1)
constexpr int M64S4_SFB1 = M64S4_SFB0 + M8_SF_BYTES;               // 512 B (1 SfAtom for B1)
constexpr int M64S4_STG = (M64S4_SFB1 + M8_SF_BYTES + 1023) & ~1023;  // 23,552 B (23.0 KiB, 1024B aligned)
constexpr int M64S4_STAGES = 4, M64S4_SC = M64S4_STAGES * M64S4_STG;
constexpr int M64S4_BAR = M64S4_SC + M64S4_STAGES * SC_BLK;
constexpr int M64S4_SMEM = M64S4_BAR + 17 * 8 + 8;                 // 95,376 B (93.1 KiB -> 2 CTAs/SM!)
static_assert(M64S4_STG % 1024 == 0, "d8 m64s4 stage raw h box at a 1,024-byte boundary");
static_assert(M64S4_SFB0 % 16 == 0, "d8 m64s4 sfb0 16-byte aligned");
static_assert(2 * (M64S4_SMEM + 1024) <= 228 * 1024, "two d8 m64s4 down CTAs per SM");

// 2-CTA N-split per 32-row MXFP8 down geometry (BM32=32 rows, N=128 cols/CTA -> 2 CTAs/SM, 256 TMEM cols!).
// Launches >=32 CTAs even at S=512 (8 MiB H_strip) and 40 CTAs (1.0 exact 2/SM wave) at S=640!
constexpr int BM32 = 32;
constexpr int M32S2_RAW = 0;                                       // 4,096 B (32 x 64 BF16 TMA box, 1024B aligned)
constexpr int M32S2_A = BM32 * BK * 2;                             // 8,192 B (128 x 64 E4M3; rows 32..127 zeroed once!)
constexpr int M32S2_SFA = M32S2_A + BM * BK;                       // 512 B (1 SfAtom; pre-filled 127u once!)
constexpr int M32S2_B = M32S2_SFA + M8_SF_BYTES;                   // 10,240 B (1 x M8_TILE: ct=0 or ct=1)
constexpr int M32S2_STG = (M32S2_B + M8_TILE + 1023) & ~1023;      // 23,552 B (23.0 KiB, 1024B aligned)
constexpr int M32S2_STAGES = 4, M32S2_SC = M32S2_STAGES * M32S2_STG;
constexpr int M32S2_BAR = M32S2_SC + M32S2_STAGES * SC_BLK;
constexpr int M32S2_SMEM = M32S2_BAR + 17 * 8 + 8;                 // 95,376 B (93.1 KiB -> 2 CTAs/SM!)
constexpr int M32_THREADS = 224;                                   // epilogue 0, 4-warp norm 1-4, load 5, MMA 6
static_assert(M32S2_STG % 1024 == 0, "d8 m32s2 stage raw h box at a 1,024-byte boundary");
static_assert(2 * (M32S2_SMEM + 1024) <= 228 * 1024, "two d8 m32s2 down CTAs per SM");
static_assert(NKB == S * PERS && (PERS % M64S2_STAGES) == 0 && (PERS % M64S4_STAGES) == 0 &&
                  (PERS % M32S2_STAGES) == 0,
              "d8 stream block count must divide evenly by stage count");

// V16.2 1-CTA-per-32-row K128 Full-Width MXFP8 down_d8 (BM32=32 rows, ALL 256+16 cols, K_STAGE=128, 3 stages, 19 warps).
// Launches Grid=(tiles128 * 4, 1, 1): 20 CTAs @ S=640 (1.000 exact 1/SM wave, ZERO cluster sync overhead!).
// Cuts redundant BF16->MXFP8 normalizer compute 4x -> 1x and H L2 TMA traffic 2x -> 1x vs 64s4 while holding 16 active
// 0-bank-conflict normalizer warps/SM, HALF the barriers/fences (64 K128 stages), 1 contiguous 40,960 B WT bulk_g2s,
// full N=128 tcgen05 MMA, 0 B spills, and 0 bit diffs vs down_mx8_64_s4_rinv!
constexpr int F32_KST = 128;                                           // 128 inputs/stage = 2 x BK (4 K32-steps)
constexpr int F32_NK128 = W / F32_KST;                                 // 64 K128 stages across W=8192
constexpr int F32_PERS128 = D / F32_KST;                               // 16 K128 stages per stream (exact!)
constexpr int F32_RAW_E = 0;                                           //  4,096 B (32 x 64 BF16 TMA box, kb_even, 1024B aligned)
constexpr int F32_RAW_O = BM32 * BK * 2;                               //  4,096 B (32 x 64 BF16 TMA box, kb_odd,  1024B aligned)
constexpr int F32_A_E = F32_RAW_O + BM32 * BK * 2;                     //  8,192 B (128 x 64 E4M3; rows 32..127 zeroed once!)
constexpr int F32_A_O = F32_A_E + BM * BK;                             //  8,192 B (128 x 64 E4M3; rows 32..127 zeroed once!)
constexpr int F32_SFA_E = F32_A_O + BM * BK;                           //    512 B (1 SfAtom; pre-filled 127u once!)
constexpr int F32_SFA_O = F32_SFA_E + M8_SF_BYTES;                     //    512 B (1 SfAtom; pre-filled 127u once!)
constexpr int F32_B = F32_SFA_O + M8_SF_BYTES;                         // 40,960 B (4 x M8_TILE: [kb_even,0|1][kb_odd,0|1])
constexpr int F32_STG = (F32_B + 4 * M8_TILE + 1023) & ~1023;          // 66,560 B (65.0 KiB, 1024B aligned)
constexpr int F32_STAGES = 3;
constexpr int F32_SC = F32_STAGES * F32_STG;                           // 199,680 B
constexpr int F32_SC_BLK = 2 * SC_BLK;                                 //    512 B (128 FP32 norm scales per K128 stage)
constexpr int F32_BAR = F32_SC + F32_STAGES * F32_SC_BLK;              // 201,216 B (13 barriers + 8B TMEM slot)
constexpr int F32_SMEM = F32_BAR + (4 * F32_STAGES + 1) * 8 + 8;       // 201,328 B (196.6 KiB <= 227 KiB)
constexpr int F32_THREADS = 608;                                       // epilogue 0, 16-warp norm 1..16, TMA 17, MMA 18
static_assert(F32_RAW_E % 1024 == 0 && F32_RAW_O % 1024 == 0 && F32_STG % 1024 == 0,
              "d8 f32_1c raw boxes and stage must be 1024B aligned");
static_assert(F32_SMEM == 201328 && F32_SMEM + 1024 <= 227 * 1024, "one d8 f32_1c down CTA per SM");
static_assert(F32_NK128 == S * F32_PERS128, "d8 f32_1c K128 stages divide streams evenly");

// V16.3 L3a: 1-CTA-per-64-row K128 Full-Width MXFP8 down_d8 (BM64=64 rows, ALL 256+16 cols, K_STAGE=128, 3 stages, 20 warps).
// Launches Grid=(tiles128 * 2, 1, 1): 20 CTAs @ S_attn=1280 (1.000 exact 1/SM wave, ZERO cluster sync overhead!).
// Doubles tcgen05 MMA M-row fill (64/128 vs 32/128), halves WT L2 reads per token vs 32_1c, keeps 16 active 0-bank-conflict
// normalizer warps/SM (1x xor-16 shuffle, 128-bit uint4 A stores), 64 K128 stages, 1 contiguous 40,960 B WT bulk_g2s,
// 220.6 KiB SMEM (<= 226 KiB), 0 B spills, and 0 bit diffs vs down_mx8_32_1c_rinv!
constexpr int F64_KST = 128;                                           // 128 inputs/stage = 2 x BK (4 K32-steps)
constexpr int F64_NK128 = W / F64_KST;                                 // 64 K128 stages across W=8192
constexpr int F64_PERS128 = D / F64_KST;                               // 16 K128 stages per stream (exact!)
constexpr int F64_RAW_E = 0;                                           //  8,192 B (64 x 64 BF16 TMA box, kb_even, 1024B aligned)
constexpr int F64_RAW_O = BM64 * BK * 2;                               //  8,192 B (64 x 64 BF16 TMA box, kb_odd,  1024B aligned)
constexpr int F64_A_E = F64_RAW_O + BM64 * BK * 2;                     //  8,192 B (128 x 64 E4M3; rows 64..127 zeroed once!)
constexpr int F64_A_O = F64_A_E + BM * BK;                             //  8,192 B (128 x 64 E4M3; rows 64..127 zeroed once!)
constexpr int F64_SFA_E = F64_A_O + BM * BK;                           //    512 B (1 SfAtom; pre-filled 127u once!)
constexpr int F64_SFA_O = F64_SFA_E + M8_SF_BYTES;                     //    512 B (1 SfAtom; pre-filled 127u once!)
constexpr int F64_B = F64_SFA_O + M8_SF_BYTES;                         // 40,960 B (4 x M8_TILE: [kb_even,0|1][kb_odd,0|1])
constexpr int F64_STG = (F64_B + 4 * M8_TILE + 1023) & ~1023;          // 74,752 B (73.0 KiB, 1024B aligned)
constexpr int F64_STAGES = 3;
constexpr int F64_SC = F64_STAGES * F64_STG;                           // 224,256 B
constexpr int F64_SC_BLK = 2 * SC_BLK;                                 //     512 B (128 FP32 norm scales per K128 stage)
constexpr int F64_BAR = F64_SC + F64_STAGES * F64_SC_BLK;              // 225,792 B (13 barriers + 8B TMEM slot)
constexpr int F64_SMEM = F64_BAR + (4 * F64_STAGES + 1) * 8 + 8;       // 225,904 B (220.6 KiB <= 226 KiB!)
constexpr int F64_THREADS = 640;                                       // epilogue 0..1, 16-warp norm 2..17, TMA 18, MMA 19
static_assert(F64_RAW_E % 1024 == 0 && F64_RAW_O % 1024 == 0 && F64_STG == 74752 && (F64_STG % 1024) == 0,
              "d8 f64_1c raw boxes and stage must be 1024B aligned");
static_assert(F64_SMEM == 225904 && F64_SMEM <= 226 * 1024 && F64_SMEM + 1024 <= 227 * 1024,
              "one d8 f64_1c down CTA per SM within 226 KiB");
static_assert(F64_NK128 == S * F64_PERS128, "d8 f64_1c K128 stages divide streams evenly");

// V15-P2b: Direct-MXFP8 down_d8 (__cluster_dims__(2,1,1), BM=128 rows, N=64 cols/CTA, K_STAGE=128, 3 stages, 0 norm warps!).
// Consumes L2-hot H_MX8 [M, 8192] (5.00 MiB/strip) + H_SF [tiles128, 64, 512 B] (160 KiB/strip) emitted directly inside
// wb_*_rinv_mx8_d8, eliminating 100% of software BF16->MXFP8 norm+quant and reducing H reads 4x -> 1x!
// Reuses pre-tiled M8_TILE W_down (2.50 MiB) byte-for-byte; 87.1 KiB SMEM & 128 TMEM cols -> 2 CTAs/SM; 20 CTAs @ S=640!
constexpr int F8_KST = 128;                                           // 128 E4M3 inputs/stage = 4 K32-steps (128B swizzle!)
constexpr int F8_NK128 = W / F8_KST;                                  // 64 K128 stages across W=8192
constexpr int F8_A_BYTES = BM * F8_KST;                               // 16,384 B (128 x 128 E4M3 TMA box, 1024B aligned)
constexpr int F8_B0_BYTES = S4_TN0 * F8_KST;                          //  8,192 B (64 x 128 E4M3 = 2 x M64S4_B0_BYTES)
constexpr int F8_B1_BYTES = S2_TN1 * F8_KST;                          //  2,048 B (16 x 128 E4M3 = 2 x M8_B1_BYTES)
constexpr int F8_A = 0;                                               //      0 B (1024B aligned)
constexpr int F8_SFA = F8_A + F8_A_BYTES;                             // 16,384 B (512 B SfAtom)
constexpr int F8_B0 = F8_SFA + M8_SF_BYTES;                           // 16,896 B (8,192 B)
constexpr int F8_B1 = F8_B0 + F8_B0_BYTES;                            // 25,088 B (2,048 B)
constexpr int F8_SFB0_E = F8_B1 + F8_B1_BYTES;                        // 27,136 B (512 B; merged even+odd in-place)
constexpr int F8_SFB0_O = F8_SFB0_E + M8_SF_BYTES;                    // 27,648 B (512 B)
constexpr int F8_SFB1_E = F8_SFB0_O + M8_SF_BYTES;                    // 28,160 B (512 B; merged even+odd in-place, do_inj)
constexpr int F8_SFB1_O = F8_SFB1_E + M8_SF_BYTES;                    // 28,672 B (512 B)
constexpr int F8_STG = (F8_SFB1_O + M8_SF_BYTES + 1023) & ~1023;      // 29,696 B (29.0 KiB, 1024B aligned)
constexpr int F8_STAGES = 3;
constexpr int F8_BAR = F8_STAGES * F8_STG;                            // 89,088 B
constexpr int F8_SMEM = F8_BAR + (3 * F8_STAGES + 1) * 8 + 8;         // 89,176 B (87.1 KiB -> 2 CTAs/SM!)
constexpr int F8_THREADS = 192;                                       // epilogue 0-3, load 4, MMA 5
static_assert(F8_STG == 29696 && (F8_STG % 1024) == 0, "d8 f8 stage A box at a 1,024-byte boundary");
static_assert(F8_SFB0_E % 16 == 0 && F8_SFB0_O % 16 == 0 && F8_SFB1_E % 16 == 0 && F8_SFB1_O % 16 == 0,
              "d8 f8 SFB buffers 16-byte aligned");
static_assert(F8_SMEM == 89176 && 2 * (F8_SMEM + 1024) <= 228 * 1024, "two d8 f8 down CTAs per SM");

// V17-B3: 1-CTA Zero-Normalizer K128 Full-Width Direct-MXFP8 down_d8 (BM32=32 or BM64=64 rows/CTA, ALL 256+16 cols!).
// Consumes L2-hot H_MX8 via single 128B-swizzled TMA box directly into rows 0..BM_ACT-1 of FM_A (rows BM_ACT..127 zeroed ONCE!),
// unpacks H_SF in a dedicated 1-warp worker, and immediately executes hardware `discard.global.L2` on every consumed 128B line
// of H_MX8 (100% race-free: single consumer CTA per row!) so dirty H_MX8 lines NEVER write back to LPDDR5X!
constexpr int FM_A = 0;                                             // 16,384 B (128 x 128 E4M3, 1024B aligned)
constexpr int FM_SFA_E = FM_A + BM * F8_KST;                        //    512 B (1 SfAtom for kb_even: s=0,1)
constexpr int FM_SFA_O = FM_SFA_E + M8_SF_BYTES;                    //    512 B (1 SfAtom for kb_odd:  s=0,1)
constexpr int FM_B = FM_SFA_O + M8_SF_BYTES;                        // 40,960 B (4 x M8_TILE: [kb_e,0|1][kb_o,0|1])
constexpr int FM_STG = (FM_B + 4 * M8_TILE + 1023) & ~1023;         // 58,368 B (57.0 KiB, 1024B aligned)
constexpr int FM_STAGES = 3;
constexpr int FM_BAR = FM_STAGES * FM_STG;                          // 175,104 B
constexpr int FM_SMEM = FM_BAR + (4 * FM_STAGES + 1) * 8 + 8;       // 175,216 B (171.1 KiB <= 227 KiB)
constexpr int FM32_THREADS = 128;                                   // epilogue 0, TMA 1, SFA+discard 2, MMA 3
constexpr int FM64_THREADS = 160;                                   // epilogue 0..1, TMA 2, SFA+discard 3, MMA 4
static_assert(FM_STG == 58368 && (FM_STG % 1024) == 0, "d8 fm stage A box at a 1,024-byte boundary");
static_assert(FM_SMEM == 175216 && FM_SMEM + 1024 <= 227 * 1024, "one d8 fm down CTA per SM");

// 2-kernel L2-pinned strip-fused wb + down64 MXFP8 geometry (BM64 = 64 rows/CTA -> 20 CTAs = 1,280 rows = 20 MiB H < 32 MiB L2!).
// Transposed tcgen05 MMA: W_down [M_hw=128, K=32] x H_norm^T [N_hw=64, K=32], reusing pre-tiled W_down (2.50 MiB) byte-for-byte.
constexpr int WD_RAW = 0;                                      // 8,192 B (64 x 64 BF16 TMA box, 1024B aligned)
constexpr int WD_H8 = BM64 * BK * 2;                           // 4,096 B (64 x 64 E4M3)
constexpr int WD_SFH = WD_H8 + BM64 * BK;                      // 512 B (1 SfAtom, rows 0..63 valid, 64..127 = 127u)
constexpr int WD_B = WD_SFH + M8_SF_BYTES;                     // 20,480 B (2 x M8_TILE: ct=0 | ct=1 contiguous!)
constexpr int WD_STG = (WD_B + 2 * M8_TILE + 1023) & ~1023;    // 33,792 B (33 KiB, 1024B aligned)
constexpr int WD_STAGES = 4, WD_SC = WD_STAGES * WD_STG;
constexpr int WD_RINV = WD_SC + WD_STAGES * SC_BLK;            // 1,024 B (64 x float4 RINV; reused for INJ kh-reduce after kb=127)
constexpr int WD_BAR = WD_RINV + BM64 * 16;                    // 13 barriers (104 B) + 8 B TMEM slot
constexpr int WD_SMEM = WD_BAR + 13 * 8 + 8;                   // 137,328 B (134.1 KiB <= 227 KiB)
constexpr int WD_THREADS = 512;                                // Stage 1: 16 warps x 4 rows; Stage 2: epilogue 0-3, norm 4-7, inj 8-11, load 12, MMA 13
constexpr int TOPK_D8 = 8, SLOTS_D8 = 9;
static_assert(WD_STG % 1024 == 0, "d8 wd64 stage raw h box at a 1,024-byte boundary");
static_assert(WD_SMEM + 1024 <= 227 * 1024, "one d8 wd64 CTA per SM");

constexpr int DB = 64, UKB = LOW / BK, NDT = D / DB;           // up: 64 dims a CTA, 4 K blocks, 32 dim tiles
constexpr int U_A = 0, U_B = BM * BK * 2, U_STG = U_B + S * DB * BK * 2;  // 49,152 bytes a stage
constexpr int U_STAGES = 2, U_BAR = U_STAGES * U_STG;
constexpr int U_HBOX = BM * DB * 2;                            // 16 KiB per-stream H box (1024B aligned)
constexpr int U_MX = 2 * U_HBOX;                               // 32 KiB: MIXED SMEM tile (disjoint from stage 0 H[0..32KiB]!)
constexpr int U_SMEM = U_BAR + 7 * 8 + 8;                      // 98,368 bytes (2 CTAs per SM)
constexpr int U_THREADS = 320;                                 // mix 0-7, load 8, MMA 9
constexpr int ACT_BLK = BM * BK * 2;                           // 16 KiB per tiled act block
constexpr int U_TILE = S * DB * BK * 2;                        // 32 KiB per pre-tiled up block
constexpr int UP_TILES = NDT * UKB;                            // 128 tiles
static_assert(2 * (U_SMEM + 1024) <= 228 * 1024, "two d8 up CTAs per SM");

// 4-subtile (256-dim) coalesced upmix geometry: 1 CTA covers 128 rows x 256 dims (4 x DB=64), 2 CTAs/SM!
// Coalesces XSM global stores to exact 32.0/32.0 B/sector (0 excessive sectors), caches SCALE in SMEM (0 global
// SCALE loads in inner mix loop), prefetches H[0] during kb=0..3 MMAs into U256_H0, and splits hready[0..3]!
constexpr int DB4 = 4 * DB;                                    // 256 dims/CTA
constexpr int NDT4 = D / DB4;                                  // 8 dim-quads/row-tile (40 CTAs @ S=640, 80 @ S=1280)
constexpr int U256_SC = 2 * U_HBOX;                            // 32,768 B (1 KiB SCALE[4][64] in Stage 0 after kb=2)
constexpr int U256_MX = U_STG + U_HBOX;                        // 65,536 B (16 KiB MIXED tile in Stage 1 after kb=3)
constexpr int U256_H0 = U_STAGES * U_STG;                      // 98,304 B (16 KiB H[0] prefetched during MMA, 1024B aligned)
constexpr int U256_BAR = U256_H0 + U_HBOX;                     // 114,688 B (12 barriers: full2, empty2, accf, hready4, scready, subdone, mixdone + 8B TMEM slot)
constexpr int U256_SMEM = U256_BAR + 12 * 8 + 8;               // 114,792 B (112.1 KiB -> 2 CTAs/SM!)
static_assert(U256_H0 % 1024 == 0, "d8 u256 H0 box at a 1,024-byte boundary");
static_assert(2 * (U256_SMEM + 1024) <= 228 * 1024, "two d8 u256 up CTAs per SM");

__device__ __forceinline__ float rinv_of(const float* PSS, int r, int st, float eps) {
  float total = 0.0f;
#pragma unroll
  for (int c = 0; c < NC; ++c) total = __fadd_rn(total, PSS[((long long)r * NC + c) * S + st]);
  return __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
}

// Exact bit-identical warp reduction for a 256-col slice when 32 lanes each hold 8 consecutive bf16^2 values.
// Matches glue._hc_writeback's 8-warp butterfly (xor 16, 8, 4, 2, 1) + warp-order sum bit for bit.
__device__ __forceinline__ float slice_sum_vec8(const float (&ss)[8]) {
  constexpr unsigned FULL = 0xffffffffu;
  float u[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) {
    const float t = __fadd_rn(ss[e], __shfl_xor_sync(FULL, ss[e], 2));  // xor 16 in 32-col warp
    u[e] = __fadd_rn(t, __shfl_xor_sync(FULL, t, 1));                   // xor 8 in 32-col warp
  }
  const float v0 = __fadd_rn(u[0], u[4]);
  const float v1 = __fadd_rn(u[1], u[5]);
  const float v2 = __fadd_rn(u[2], u[6]);
  const float v3 = __fadd_rn(u[3], u[7]);
  const float wsum = __fadd_rn(__fadd_rn(v0, v2), __fadd_rn(v1, v3));
  float total = 0.0f;
#pragma unroll
  for (int w = 0; w < 8; ++w) total = __fadd_rn(total, __shfl_sync(FULL, wsum, 4 * w));
  return total;
}

#if TF_TH_TC
__device__ __forceinline__ uint64_t evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint4 ld_l2_256_hint_v4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ uint4 ld_evict_256_v4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ float4 ld_evict_256_f4(const void* p, uint64_t hint) {
  float4 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ void tma2d_hint(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t b,
                                           uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(b), "l"(hint)
      : "memory");
}
__device__ __forceinline__ void bulk_g2s_hint(uint32_t dst, const void* src, uint32_t bytes, uint32_t b,
                                              uint64_t hint) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" ::
          "r"(dst),
      "l"(src), "r"(bytes), "r"(b), "l"(hint)
      : "memory");
}
__device__ __forceinline__ uint4 ld_l2_hint_v4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ void st_l2_hint_v4(void* p, uint4 v, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z),
               "r"(v.w), "l"(hint)
               : "memory");
}
__device__ __forceinline__ void tma2d_evict(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t b) {
  const uint64_t hint = 0x12F0000000000000ULL;  // L2::evict_first
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(b), "l"(hint)
      : "memory");
}
__device__ __forceinline__ void st_cs_v4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ float4 ld_cs_f4(const void* p) {
  float4 v;
  asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint32_t f2bf2(float a, float b) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
  return r;
}
__device__ __forceinline__ uint32_t mul_bf2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
__device__ __forceinline__ void e4m3_to_bf16x2_pair(uint32_t word, uint32_t& p0, uint32_t& p1) {
  asm("{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, %2;\n\t"
      "cvt.rn.bf16x2.e4m3x2 %0, lo;\n\tcvt.rn.bf16x2.e4m3x2 %1, hi;\n\t}"
      : "=r"(p0), "=r"(p1)
      : "r"(word));
}

__device__ __forceinline__ uint32_t scale_bf16x2_slow(uint32_t bf2, uint32_t e) {
  if (e == 255u) return 0x7fc07fc0u;
  const int sh = static_cast<int>(e) - 127;
  const float a = ldexpf(__uint_as_float(bf2 << 16), sh);
  const float b = ldexpf(__uint_as_float(bf2 & 0xFFFF0000u), sh);
  return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(a))) |
         (static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16_rn(b))) << 16);
}
__host__ __device__ __forceinline__ uint32_t off_fp8(int R, int r, int k) {
  return (uint32_t)((k >> 4) * (R * 16) + r * 16 + (k & 15));
}
__device__ __forceinline__ uint64_t sdesc_sf(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)(128u >> 4) << 16) | ((uint64_t)(128u >> 4) << 32) |
         (1ull << 46);
}
__device__ constexpr uint32_t idesc_mxf8(uint32_t n, uint32_t sf_id) {
  return ((sf_id & 3u) << 4) | ((n >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) | ((sf_id & 3u) << 29);
}
__device__ __forceinline__ void cp_sf_e(uint32_t tmem_col, uint64_t sdesc) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n" ::"r"(tmem_col),
      "l"(sdesc)
      : "memory");
}
__device__ __forceinline__ void mma_mxf8_e(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa,
                                           uint32_t sfb, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc)
      : "memory");
}
__device__ __forceinline__ uint32_t f4_to_e4m3x4_hc(float a, float b, float c, float d) {
  uint32_t out;
  asm("{\n\t.reg .b16 lo, hi;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n\t"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n\t"
      "mov.b32 %0, {lo, hi};\n\t}\n"
      : "=r"(out)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return out;
}
__device__ __forceinline__ uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
  return r;
}
__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.aligned;\nbarrier.cluster.wait.aligned;\n" ::: "memory");
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t addr, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(addr), "r"(rank));
  return r;
}
__device__ __forceinline__ void bar_expect_cluster(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, [%0], %1;\n" ::"r"(b), "r"(bytes)
               : "memory");
}
__device__ __forceinline__ void tma2d_mcast(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t b,
                                            uint16_t cta_mask, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5, %6;\n" ::"r"(dst),
      "l"(reinterpret_cast<uint64_t>(map)), "r"(x), "r"(y), "r"(b), "h"(cta_mask), "l"(hint)
      : "memory");
}
__device__ __forceinline__ void bulk_mcast(uint32_t dst, const void* src, uint32_t bytes, uint32_t b,
                                           uint16_t cta_mask, uint64_t hint) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4, %5;\n" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(b), "h"(cta_mask), "l"(hint)
      : "memory");
}
__device__ __forceinline__ float mxfp8_scale_from_amax(bool ok, float amax, uint32_t& e_out) {
  float inv_s = 1.0f;
  rht4_epi::mxfp8_ue8m0_from_amax(amax, ok, e_out, inv_s);
  return inv_s;
}
__device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint2 ld_evict_256_u2(const void* p, uint64_t hint) {
  uint2 v;
  asm volatile("ld.global.L1::no_allocate.L2::256B.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ uint2 ld_l2_256_hint_u2(const void* p, uint64_t hint) {
  uint2 v;
  asm volatile("ld.global.L2::256B.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(hint));
  return v;
}
__device__ __forceinline__ void st_l2_hint_u2(void* p, uint2 v, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n" ::"l"(p), "r"(v.x), "r"(v.y), "l"(hint)
               : "memory");
}
__device__ __forceinline__ void st_l2_hint_u32(void* p, uint32_t v, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;\n" ::"l"(p), "r"(v), "l"(hint) : "memory");
}
__device__ __forceinline__ void v17b_l2_discard_128(const void* p) {
#if TF_TH_TC
  asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
#else
  (void)p;
#endif
}
__device__ __forceinline__ uint64_t sdesc128_km(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) |
         (2ull << 61);
}
// Shared inline Block-64 RHT + NVFP4 emit step for upmix_256 (100% bit-exact to rht4_epi / thor_lane_quant_rht4_nvfp4):
//   - Packs 4 consecutive 32-bit E2M1 words via warp shuffles into 100% 128-bit `uint4` (`st.global.cs.v4.u32`)
//     coalesced streaming stores (cc==0 & cc==4 write 32 B = 1 full 32B sector per row -> 32.0/32.0 B/sector!).
//   - Returns packed 4-byte SF word at cc==0 so caller coalesces 4 rows into one 16-byte `uint4` SfAtom store.
__device__ __forceinline__ uint32_t upmix_rht4_nvfp4_step(const uint4& raw, long long row, int jt, int cc, float act_gs,
                                                          uint8_t* __restrict__ OUT_Q, bool valid) {
  constexpr unsigned FULL = 0xffffffffu;
  float v[8];
  rht4_epi::unpack_bf16x8_rht64_signs(raw, jt, cc, v);
  rht4_epi::fwht64_8x8_reg(v, cc, FULL);
  float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                     fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
  uint32_t sf8 = valid ? rht4_epi::cvt_e4m3_byte(amax * (act_gs * (1.0f / 6.0f))) : 0u;
  if (valid && amax > 0.0f && sf8 == 0u) sf8 = 1u;
  const float mul = valid ? (rht4_epi::W4_INV_E4M3[sf8 & 127u] * (act_gs * 0.25f)) : 0.0f;
  uint32_t qword = 0u;
  if (valid) {
    const uint32_t q0 = rht4_epi::cvt_e2m1x2_f32(v[0] * mul, v[1] * mul);
    const uint32_t q1 = rht4_epi::cvt_e2m1x2_f32(v[2] * mul, v[3] * mul);
    const uint32_t q2 = rht4_epi::cvt_e2m1x2_f32(v[4] * mul, v[5] * mul);
    const uint32_t q3 = rht4_epi::cvt_e2m1x2_f32(v[6] * mul, v[7] * mul);
    qword = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  }
  const uint32_t qw1 = __shfl_down_sync(FULL, qword, 1);
  const uint32_t qw2 = __shfl_down_sync(FULL, qword, 2);
  const uint32_t qw3 = __shfl_down_sync(FULL, qword, 3);
  if (valid && (cc & 3) == 0) {
    st_cs_v4(OUT_Q + row * (D >> 1) + jt * 32 + (cc << 2), make_uint4(qword, qw1, qw2, qw3));
  }
  const uint32_t s1 = __shfl_down_sync(FULL, sf8, 2);
  const uint32_t s2 = __shfl_down_sync(FULL, sf8, 4);
  const uint32_t s3 = __shfl_down_sync(FULL, sf8, 6);
  return (sf8 & 0xFFu) | ((s1 & 0xFFu) << 8) | ((s2 & 0xFFu) << 16) | ((s3 & 0xFFu) << 24);
}
#endif

__device__ __forceinline__ float ue8m0_to_f32_hc(uint32_t e) {
  return (e >= 1u && e <= 254u) ? __uint_as_float(e << 23) : ldexpf(1.0f, static_cast<int>(e) - 127);
}

__device__ __forceinline__ void tile_bf16_impl(const uint32_t* __restrict__ P, uint4* __restrict__ OUT, int up, int n_rows) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (!up) {
    constexpr int PER_KB = (TN0 + TN1) * 8;  // 2,176 uint4s per K block
    if (c >= NKB * PER_KB) return;
    const int kb = c / PER_KB, q = c - kb * PER_KB;
    int n, kgrp;
    if (q < TN0 * 8) {
      kgrp = q / TN0;
      n = q - kgrp * TN0;
    } else {
      const int q1 = q - TN0 * 8;
      kgrp = q1 / TN1;
      n = TN0 + (q1 - kgrp * TN1);
    }
    if (n >= n_rows) {
      OUT[c] = make_uint4(0u, 0u, 0u, 0u);
      return;
    }
    const int ntile = n >> 6, jj = (n >> 3) & 7, rr = n & 7, kt = kgrp >> 1, half = kgrp & 1;
    const uint32_t* src = P + ((((long long)(ntile * NKB + kb) * 8 + jj) * 4 + kt) * 32 + rr * 4) * 2 + half;
    OUT[c] = make_uint4(src[0], src[2], src[4], src[6]);
  } else {
    constexpr int TOTAL = UP_TILES * S * 8 * DB;  // 262,144 uint4s
    if (c >= TOTAL) return;
    const int t = c >> 9, q = c & 511, kgrp = q >> 6, r = q & 63;
    const int s = t & 3, jk = t >> 2, kb = jk & 3, jt = jk >> 2;
    const int n = s * D + jt * DB + r;
    const int ntile = n >> 6, jj = (n >> 3) & 7, rr = n & 7, kt = kgrp >> 1, half = kgrp & 1;
    const uint32_t* src = P + ((((long long)(ntile * UKB + kb) * 8 + jj) * 4 + kt) * 32 + rr * 4) * 2 + half;
    OUT[c] = make_uint4(src[0], src[2], src[4], src[6]);
  }
}

__device__ __forceinline__ void tile_mx8_impl(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                                              uint4* __restrict__ OUT, int up, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int q = id & 3, grp4 = id >> 2;
  int kb, n, h, KG;
  long long out_idx;
  if (!up) {
    constexpr int GRP_PER_KB = (TN0 + TN1) * 2;  // 544 groups of 4 threads per K block
    if (grp4 >= NKB * GRP_PER_KB) return;
    kb = grp4 / GRP_PER_KB;
    const int rem = grp4 - kb * GRP_PER_KB;
    n = rem >> 1;
    h = rem & 1;
    KG = NKB;
    const int kgrp = h * 4 + q;
    out_idx = (n < TN0) ? ((long long)kb * (TN0 + TN1) * 8 + (long long)kgrp * TN0 + n)
                        : ((long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)kgrp * TN1 + (n - TN0));
  } else {
    constexpr int TOTAL_GRP = UP_TILES * S * DB * 2;  // 65,536 groups of 4 threads
    if (grp4 >= TOTAL_GRP) return;
    const int t = grp4 >> 7, rem = grp4 & 127;
    const int r = rem >> 1;
    h = rem & 1;
    const int s = t & 3, jk = t >> 2;
    kb = jk & 3;
    const int jt = jk >> 2;
    n = s * D + jt * DB + r;
    KG = UKB;
    const int kgrp = h * 4 + q;
    out_idx = (long long)t * 512 + (long long)kgrp * DB + r;
  }
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + q;
  const long long tg = (long long)ntile * KG + kb;
  const long long code_idx = (((tg * 8 + a) * 32 + lane) * 2) + h;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint32_t e = SCALES[(tg * 64 + (ns & 63)) * 2 + h];
  uint32_t r0, r1, r2, r3;
  e4m3_to_bf16x2_pair(w.x, r0, r1);
  e4m3_to_bf16x2_pair(w.y, r2, r3);
  if (e >= 10u && e <= 246u) {
    const uint32_t sc2 = (e << 7) | (e << 23);
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r0) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r1) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r2) : "r"(sc2));
    asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(r3) : "r"(sc2));
  } else {
    r0 = scale_bf16x2_slow(r0, e);
    r1 = scale_bf16x2_slow(r1, e);
    r2 = scale_bf16x2_slow(r2, e);
    r3 = scale_bf16x2_slow(r3, e);
  }
  constexpr unsigned mask = 0xffffffffu;
  const uint32_t u0 = __shfl_xor_sync(mask, (q & 1) ? r0 : r1, 1);
  const uint32_t u2 = __shfl_xor_sync(mask, (q & 1) ? r2 : r3, 1);
  if (q & 1) { r0 = u0; r2 = u2; } else { r1 = u0; r3 = u2; }
  const uint32_t v0 = __shfl_xor_sync(mask, (q & 2) ? r0 : r2, 2);
  const uint32_t v1 = __shfl_xor_sync(mask, (q & 2) ? r1 : r3, 2);
  if (q & 2) { r0 = v0; r1 = v1; } else { r2 = v0; r3 = v1; }
  OUT[out_idx] = valid ? make_uint4(r0, r1, r2, r3) : make_uint4(0u, 0u, 0u, 0u);
#else
  __trap();
#endif
}

__device__ __forceinline__ void tile_rht4_impl(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                                               const float* __restrict__ ROW_SCALES, uint4* __restrict__ OUT,
                                               int up, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = id & 3, grp4 = id >> 2;
  int kb, n, KG;
  long long out0_idx, out1_idx;
  if (!up) {
    constexpr int GRP_PER_KB = TN0 + TN1;  // 272 rows per K block (multiple of 8 -> exact warp multiple)
    if (grp4 >= NKB * GRP_PER_KB) return;
    kb = grp4 / GRP_PER_KB;
    n = grp4 - kb * GRP_PER_KB;
    KG = NKB;
    if (n < TN0) {
      out0_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)c * TN0 + n;
      out1_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)(c + 4) * TN0 + n;
    } else {
      const int n1 = n - TN0;
      out0_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)c * TN1 + n1;
      out1_idx = (long long)kb * (TN0 + TN1) * 8 + (long long)TN0 * 8 + (long long)(c + 4) * TN1 + n1;
    }
  } else {
    constexpr int TOTAL_GRP = UP_TILES * S * DB;  // 32,768 groups of 4 threads
    if (grp4 >= TOTAL_GRP) return;
    const int t = grp4 >> 6, r = grp4 & 63;
    const int s = t & 3, jk = t >> 2;
    kb = jk & 3;
    const int jt = jk >> 2;
    n = s * D + jt * DB + r;
    KG = UKB;
    out0_idx = (long long)t * 512 + (long long)c * DB + r;
    out1_idx = (long long)t * 512 + (long long)(c + 4) * DB + r;
  }
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + c;
  const long long tg = (long long)ntile * KG + kb;
  const long long code_idx = (tg * 8 + a) * 32 + lane;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint32_t sc4 = reinterpret_cast<const uint32_t*>(SCALES)[tg * 64 + (ns & 63)];
  const float rs = valid ? ROW_SCALES[ns] : 0.0f;
  uint4 out0, out1;
  tf_rht4::unpack_inv_rht64_4lane_bf16(w, sc4, rs, kb, c, out0, out1);
  OUT[out0_idx] = valid ? out0 : make_uint4(0u, 0u, 0u, 0u);
  OUT[out1_idx] = valid ? out1 : make_uint4(0u, 0u, 0u, 0u);
#else
  __trap();
#endif
}

__device__ __forceinline__ void down_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                          const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                          uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                          float4* __restrict__ RINV, int M, float eps, int N,
                                          const CUtensorMap* tmh) {
#if TF_TH_TC
  (void)H;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + D_BAR, aready = full + 8 * D_STAGES, empty = aready + 8 * D_STAGES;
  const uint32_t accf = empty + 8 * D_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + D_BAR + 10 * 8);
  if (tid == 0) {
    for (int i = 0; i < D_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 12) {
    if (lane == 0) {
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % D_STAGES;
        bar_wait(empty + 8 * st, ((kb / D_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * D_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + D_TILE + SC_BLK);
        tma2d(stg + D_RAW, tmh, kb * BK, m0, full + 8 * st);
        bulk_g2s(stg + D_B0, WT + (long long)kb * (D_TILE / 16), D_TILE, full + 8 * st);
        bulk_g2s(base + D_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id256 = idesc_bf16(TN0), id16 = idesc_bf16(TN1);
    const bool do_inj = N > LOW;
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES;
      bar_wait(aready + 8 * st, (kb / D_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * D_STG;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint64_t ad = kdesc(stg + D_A, BM, s);
        const uint32_t acc = (kb > 0 || s > 0) ? 1u : 0u;
        mma_s(tm, ad, kdesc(stg + D_B0, TN0, s), id256, acc);
        if (do_inj) mma_s(tm + TN0, ad, kdesc(stg + D_B1, TN1, s), id16, acc);
      }
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4) {
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    float ri[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
    if (ok && kh == 0) RINV[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % D_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + D_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / D_STAGES) & 1);
      const unsigned char* raw = sm + st * D_STG + D_RAW + r * 128;
      unsigned char* a = sm + st * D_STG + D_A;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        uint4 o;
        o.x = pack(nrm(lo(v.x), rv, s0.x), nrm(hi(v.x), rv, s0.y));
        o.y = pack(nrm(lo(v.y), rv, s0.z), nrm(hi(v.y), rv, s0.w));
        o.z = pack(nrm(lo(v.z), rv, s1.x), nrm(hi(v.z), rv, s1.y));
        o.w = pack(nrm(lo(v.w), rv, s1.z), nrm(hi(v.w), rv, s1.w));
        *reinterpret_cast<uint4*>(a + off(BM, r, kh * 32 + 8 * g)) = o;
      }
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        ACT[((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16] = o;
      }
    }
    if (N > LOW) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
          if (LOW + i < N) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 512);
#endif
}

// Pre-tile qmmf-packed MXFP8 down weight into [NKB=128][2 ct] blocks of M8_TILE (10,240 B) for 516 TF down_d8_mx8.
// Exact bit-for-bit E4M3 codes and UE8M0 scales from checkpoint (zero re-quantization!).
// Grid covers NKB * (256 + 16) * 2 groups of 4 threads (544 * 128 * 4 = 278,528 threads = 1,088 blocks of 256).
__device__ __forceinline__ void tile_down_mx8_fp8_impl(const uint8_t* __restrict__ CODES,
                                                       const uint8_t* __restrict__ SCALES,
                                                       uint8_t* __restrict__ OUT, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int q = id & 3, grp4 = id >> 2;
  constexpr int GRP_PER_KB = (TN0 + TN1) * 2;  // 544 groups of 4 threads per K block
  if (grp4 >= NKB * GRP_PER_KB) return;
  const int kb = grp4 / GRP_PER_KB;
  const int rem = grp4 - kb * GRP_PER_KB;
  const int n = rem >> 1;
  const int h = rem & 1;
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + q;
  const long long tg = (long long)ntile * NKB + kb;
  const long long code_idx = (((tg * 8 + a) * 32 + lane) * 2) + h;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint8_t e = valid ? SCALES[(tg * 64 + (ns & 63)) * 2 + h] : static_cast<uint8_t>(127u);
  // 4x4 transpose across q = 0..3 into contiguous 8 E4M3 bytes per thread (matches thor_lane_repack_mxfp8).
  constexpr unsigned mask = 0xffffffffu;
  uint32_t p0 = w.x & 0xFFFFu, p1 = w.x >> 16;
  uint32_t p2 = w.y & 0xFFFFu, p3 = w.y >> 16;
  const uint32_t t0 = __shfl_xor_sync(mask, (q & 1) ? p0 : p1, 1);
  const uint32_t t2 = __shfl_xor_sync(mask, (q & 1) ? p2 : p3, 1);
  if (q & 1) { p0 = t0; p2 = t2; } else { p1 = t0; p3 = t2; }
  uint32_t w_lo = p0 | (p1 << 16);
  uint32_t w_hi = p2 | (p3 << 16);
  const uint32_t u = __shfl_xor_sync(mask, (q & 2) ? w_lo : w_hi, 2);
  if (q & 2) { w_lo = u; } else { w_hi = u; }
  const uint2 out_q = valid ? make_uint2(w_lo, w_hi) : make_uint2(0u, 0u);
  const int k_off = h * 32 + q * 8;
  if (n < TN0) {
    const int ct = n >> 7;
    const int r = n & 127;
    uint8_t* blk = OUT + (long long)(kb * 2 + ct) * M8_TILE;
    *reinterpret_cast<uint2*>(blk + off_fp8(S2_TN0, r, k_off)) = out_q;
    uint8_t* sfb0 = blk + M8_B0_BYTES + M8_B1_BYTES;
    const int sf_base = (r & 31) * 16 + (r >> 5) * 4;
    if (q == 0) sfb0[sf_base + h] = e;
    if (q == 1) sfb0[sf_base + 2 + h] = static_cast<uint8_t>(127u);
    // Fill unused SFB1 rows (r >= 16) with safe 127u scale so SFB1 is 100% initialized without extra memset.
    if (ct == 1 && r >= S2_TN1) {
      uint8_t* sfb1 = sfb0 + M8_SF_BYTES;
      if (q == 0) sfb1[sf_base + h] = static_cast<uint8_t>(127u);
      if (q == 1) sfb1[sf_base + 2 + h] = static_cast<uint8_t>(127u);
    }
  } else {
    const int r = n - TN0;
    uint8_t* blk = OUT + (long long)(kb * 2 + 1) * M8_TILE;
    *reinterpret_cast<uint2*>(blk + M8_B0_BYTES + off_fp8(S2_TN1, r, k_off)) = out_q;
    uint8_t* sfb1 = blk + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES;
    const int sf_base = r * 16;
    if (q == 0) sfb1[sf_base + h] = e;
    if (q == 1) sfb1[sf_base + 2 + h] = static_cast<uint8_t>(127u);
  }
#else
  __trap();
#endif
}

// Pre-tile RHT-NVFP4 down weight into [NKB=128][2 ct] blocks of M8_TILE (10,240 B) for 516 TF down_d8_mx8.
// Grid covers NKB * 272 groups of 4 threads (139,264 threads = 544 blocks of 256).
__device__ __forceinline__ void tile_down_rht4_fp8_impl(const uint8_t* __restrict__ CODES,
                                                        const uint8_t* __restrict__ SCALES,
                                                        const float* __restrict__ ROW_SCALES,
                                                        uint8_t* __restrict__ OUT, int n_rows) {
#if TF_TH_TC
  const int id = blockIdx.x * blockDim.x + threadIdx.x;
  const int c = id & 3, grp4 = id >> 2;
  constexpr int GRP_PER_KB = TN0 + TN1;  // 272 rows per K block
  if (grp4 >= NKB * GRP_PER_KB) return;
  const int kb = grp4 / GRP_PER_KB;
  const int n = grp4 - kb * GRP_PER_KB;
  const bool valid = n < n_rows;
  const int ns = valid ? n : 0;
  const int ntile = ns >> 6, a = (ns >> 3) & 7, rr = ns & 7, lane = rr * 4 + c;
  const long long tg = (long long)ntile * NKB + kb;
  const long long code_idx = (tg * 8 + a) * 32 + lane;
  const uint2 w = reinterpret_cast<const uint2*>(CODES)[code_idx];
  const uint32_t sc4 = reinterpret_cast<const uint32_t*>(SCALES)[tg * 64 + (ns & 63)];
  const float rs = valid ? ROW_SCALES[ns] : 0.0f;
  float h0[8], h1[8];
  tf_rht4::unpack_inv_rht64_4lane(w, sc4, rs, kb, c, h0, h1);
  constexpr unsigned full = 0xffffffffu;
  auto emit_half = [&](int h, const float (&f)[8]) {
    float amax = fmaxf(fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3]))),
                       fmaxf(fmaxf(fabsf(f[4]), fabsf(f[5])), fmaxf(fabsf(f[6]), fabsf(f[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(full, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(full, amax, 2));
    uint32_t e = 127u;
    float inv_s = 1.0f;
    if (valid && amax > 0.0f) {
      const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
      e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
      e = min(max(e, 1u), 254u);
      inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
    }
    uint2 out_q = make_uint2(0u, 0u);
    if (valid) {
      out_q = make_uint2(f4_to_e4m3x4_hc(f[0] * inv_s, f[1] * inv_s, f[2] * inv_s, f[3] * inv_s),
                         f4_to_e4m3x4_hc(f[4] * inv_s, f[5] * inv_s, f[6] * inv_s, f[7] * inv_s));
    }
    const int k_off = h * 32 + c * 8;
    if (n < TN0) {
      const int ct = n >> 7;
      const int r = n & 127;
      uint8_t* blk = OUT + (long long)(kb * 2 + ct) * M8_TILE;
      *reinterpret_cast<uint2*>(blk + off_fp8(S2_TN0, r, k_off)) = out_q;
      uint8_t* sfb0 = blk + M8_B0_BYTES + M8_B1_BYTES;
      const int sf_base = (r & 31) * 16 + (r >> 5) * 4;
      if (c == 0) sfb0[sf_base + h] = static_cast<uint8_t>(e);
      if (c == 1) sfb0[sf_base + 2 + h] = static_cast<uint8_t>(127u);
      if (ct == 1 && r >= S2_TN1) {
        uint8_t* sfb1 = sfb0 + M8_SF_BYTES;
        if (c == 0) sfb1[sf_base + h] = static_cast<uint8_t>(127u);
        if (c == 1) sfb1[sf_base + 2 + h] = static_cast<uint8_t>(127u);
      }
    } else {
      const int r = n - TN0;
      uint8_t* blk = OUT + (long long)(kb * 2 + 1) * M8_TILE;
      *reinterpret_cast<uint2*>(blk + M8_B0_BYTES + off_fp8(S2_TN1, r, k_off)) = out_q;
      uint8_t* sfb1 = blk + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES;
      const int sf_base = r * 16;
      if (c == 0) sfb1[sf_base + h] = static_cast<uint8_t>(e);
      if (c == 1) sfb1[sf_base + 2 + h] = static_cast<uint8_t>(127u);
    }
  };
  emit_half(0, h0);
  emit_half(1, h1);
#else
  __trap();
#endif
}

// 2-CTA-per-row-tile bit-exact BF16 down_d8 (grid = 2 * tiles -> 20 CTAs for 1280-row L2-pinned strips = 100% SM util!).
// Consumes the exact same pre-tiled BF16 WT layout as down_impl (8x 2 KiB bulk copies per K-block).
__device__ __forceinline__ void down_s2_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                             const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                             uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                             float4* __restrict__ RINV, int M, float eps, int N,
                                             const CUtensorMap* tmh) {
#if TF_TH_TC
  (void)H;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x >> 1, ct = blockIdx.x & 1, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + S2_BAR, aready = full + 8 * S2_STAGES, empty = aready + 8 * S2_STAGES;
  const uint32_t accf = empty + 8 * S2_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + S2_BAR + 13 * 8);
  if (tid == 0) {
    for (int i = 0; i < S2_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 1) && (N > LOW);
  if (warp == 12) {
    if (lane == 0) {
      const uint8_t* wt_bytes = reinterpret_cast<const uint8_t*>(WT);
      const uint32_t b_bytes = S2_B0_BYTES + (do_inj ? S2_B1_BYTES : 0);
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % S2_STAGES;
        bar_wait(empty + 8 * st, ((kb / S2_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * S2_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + b_bytes + SC_BLK);
        tma2d(stg + S2_RAW, tmh, kb * BK, m0, full + 8 * st);
        const uint8_t* wk = wt_bytes + (long long)kb * D_TILE;
#pragma unroll
        for (int kg = 0; kg < 8; ++kg) {
          bulk_g2s(stg + S2_B0 + kg * (S2_TN0 * 16), wk + kg * (TN0 * 16) + ct * (S2_TN0 * 16), S2_TN0 * 16,
                   full + 8 * st);
        }
        if (do_inj) bulk_g2s(stg + S2_B1, wk + D_B0_BYTES, S2_B1_BYTES, full + 8 * st);
        bulk_g2s(base + S2_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id128 = idesc_bf16(S2_TN0), id16 = idesc_bf16(S2_TN1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % S2_STAGES;
      bar_wait(aready + 8 * st, (kb / S2_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * S2_STG;
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint64_t ad = kdesc(stg + S2_A, BM, s);
        const uint32_t acc = (kb > 0 || s > 0) ? 1u : 0u;
        mma_s(tm, ad, kdesc(stg + S2_B0, S2_TN0, s), id128, acc);
        if (do_inj) mma_s(tm + S2_TN0, ad, kdesc(stg + S2_B1, S2_TN1, s), id16, acc);
      }
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4) {
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    float ri[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
    if (ok && kh == 0 && ct == 0) RINV[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % S2_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + S2_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / S2_STAGES) & 1);
      const unsigned char* raw = sm + st * S2_STG + S2_RAW + r * 128;
      unsigned char* a = sm + st * S2_STG + S2_A;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        uint4 o;
        o.x = pack(nrm(lo(v.x), rv, s0.x), nrm(hi(v.x), rv, s0.y));
        o.y = pack(nrm(lo(v.y), rv, s0.z), nrm(hi(v.y), rv, s0.w));
        o.z = pack(nrm(lo(v.z), rv, s1.x), nrm(hi(v.z), rv, s1.y));
        o.w = pack(nrm(lo(v.w), rv, s1.z), nrm(hi(v.w), rv, s1.w));
        *reinterpret_cast<uint4*>(a + off(BM, r, kh * 32 + 8 * g)) = o;
      }
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 4; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = ct * S2_TN0 + 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        ACT[((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16] = o;
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S2_TN0, v16);
      if (row < M) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
          if (LOW + i < N) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 256);
#endif
}

// 516 TF sm_110a MXFP8 (kind::mxf8f6f4.block_scale, UE8M0 gs=32) 2-CTA-per-row-tile down_d8!
// Each normalizer thread already owns 32 contiguous elements = 1 exact MXFP8 block (0 warp shuffles!).
// Grid = 2 * tiles -> 20 CTAs for 1280-row L2-pinned strips = 100% Thor SM utilization, 0 spills.
// DIRECT_RINV=true consumes RINV_IN directly from wb_*_rinv_d8 (0 PSS reads, 0 divs/sqrts, 0 RINV writes),
// writes ACT via L2::evict_last, and coalesces INJ into a single 8-byte uint2 store.
template <bool DIRECT_RINV = false>
__device__ __forceinline__ void down_mx8_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                              const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                              uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                              const float4* __restrict__ RINV_IN, float4* __restrict__ RINV_OUT,
                                              int M, float eps, int N, const CUtensorMap* tmh) {
#if TF_TH_TC
  (void)H;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x >> 1, ct = blockIdx.x & 1, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + M8_BAR, aready = full + 8 * M8_STAGES, empty = aready + 8 * M8_STAGES;
  const uint32_t accf = empty + 8 * M8_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M8_BAR + 13 * 8);
  if (tid == 0) {
    for (int i = 0; i < M8_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 1) && (N > LOW);
  if (warp == 12) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % M8_STAGES;
        bar_wait(empty + 8 * st, ((kb / M8_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * M8_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + M8_TILE + SC_BLK);
        tma2d_hint(stg + M8_RAW, tmh, kb * BK, m0, full + 8 * st, pol_keep);
        bulk_g2s_hint(stg + M8_B, WT + (long long)(kb * 2 + ct) * M8_TILE, M8_TILE, full + 8 * st, pol_keep);
        bulk_g2s(base + M8_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M8_STAGES;
      bar_wait(aready + 8 * st, (kb / M8_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * M8_STG;
      const uint32_t tsfa = tm + 256 + (uint32_t)(st * 4);
      const uint32_t tsfb0 = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfb1 = tm + 288 + (uint32_t)(st * 4);
      cp_sf_e(tsfa, sdesc_sf(stg + M8_SFA));
      cp_sf_e(tsfb0, sdesc_sf(stg + M8_B + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb1, sdesc_sf(stg + M8_B + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      const uint64_t ad0 = kdesc(stg + M8_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M8_A, BM, 1);
      mma_mxf8_e(tm, ad0, kdesc(stg + M8_B, S2_TN0, 0), id128_0, tsfa, tsfb0, kb > 0 ? 1u : 0u);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad0, kdesc(stg + M8_B + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa, tsfb1, kb > 0 ? 1u : 0u);
      mma_mxf8_e(tm, ad1, kdesc(stg + M8_B, S2_TN0, 1), id128_1, tsfa, tsfb0, 1u);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad1, kdesc(stg + M8_B + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa, tsfb1, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4) {
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    const int sfa_base = (r & 31) * 16 + (r >> 5) * 4;
    float ri[4];
    if constexpr (DIRECT_RINV) {
      const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      ri[0] = ri4.x;
      ri[1] = ri4.y;
      ri[2] = ri4.z;
      ri[3] = ri4.w;
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
      if (ok && kh == 0 && ct == 0) RINV_OUT[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    }
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M8_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + M8_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / M8_STAGES) & 1);
      const unsigned char* raw = sm + st * M8_STG + M8_RAW + r * 128;
      unsigned char* a = sm + st * M8_STG + M8_A;
      unsigned char* sfa = sm + st * M8_STG + M8_SFA;
      float f[32];
      float amax = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        f[8 * g + 0] = nrm(lo(v.x), rv, s0.x); f[8 * g + 1] = nrm(hi(v.x), rv, s0.y);
        f[8 * g + 2] = nrm(lo(v.y), rv, s0.z); f[8 * g + 3] = nrm(hi(v.y), rv, s0.w);
        f[8 * g + 4] = nrm(lo(v.z), rv, s1.x); f[8 * g + 5] = nrm(hi(v.z), rv, s1.y);
        f[8 * g + 6] = nrm(lo(v.w), rv, s1.z); f[8 * g + 7] = nrm(hi(v.w), rv, s1.w);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[8 * g + i]));
      }
      uint32_t e = 127u;
      float inv_s = 1.0f;
      if (ok && amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        e = min(max(e, 1u), 254u);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
      }
#pragma unroll
      for (int h16 = 0; h16 < 2; ++h16) {
        const int b0 = 16 * h16;
        uint32_t q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j] = f4_to_e4m3x4_hc(f[b0 + 4 * j + 0] * inv_s, f[b0 + 4 * j + 1] * inv_s,
                                 f[b0 + 4 * j + 2] * inv_s, f[b0 + 4 * j + 3] * inv_s);
        }
        *reinterpret_cast<uint4*>(a + off_fp8(BM, r, kh * 32 + b0)) = make_uint4(q[0], q[1], q[2], q[3]);
      }
      sfa[sfa_base + kh] = static_cast<uint8_t>(e);
      sfa[sfa_base + 2 + kh] = static_cast<uint8_t>(127u);
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 4; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = ct * S2_TN0 + 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        uint4* act_dst = ACT + ((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16;
        if constexpr (DIRECT_RINV) {
          st_l2_hint_v4(act_dst, o, pol_keep);
        } else {
          *act_dst = o;
        }
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S2_TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          *reinterpret_cast<uint2*>(INJ + (long long)row * S) = make_uint2(pack(g[0], g[1]), pack(g[2], g[3]));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 512);
#endif
}

// 1-CTA full-width (256 + 16 cols) 516 TF MXFP8 down_d8: reads H via L2::evict_first and normalizes/quantizes ONCE
// per 128-row tile (halving H TMA reads, normalizer compute, and CTA count vs 2-CTA when strip_rows == 0!).
// Consumes the exact same cached WT layout [NKB=128][2 ct][10,240 B] via one contiguous 20,480 B bulk_g2s per K-block.
__device__ __forceinline__ void down_mx8_1c_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                 const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                 uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                                 float4* __restrict__ RINV, int M, float eps, int N,
                                                 const CUtensorMap* tmh) {
#if TF_TH_TC
  (void)H;
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + M1_BAR, aready = full + 8 * M1_STAGES, empty = aready + 8 * M1_STAGES;
  const uint32_t accf = empty + 8 * M1_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M1_BAR + 13 * 8);
  if (tid == 0) {
    for (int i = 0; i < M1_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 13) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;
  if (warp == 12) {
    if (lane == 0) {
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % M1_STAGES;
        bar_wait(empty + 8 * st, ((kb / M1_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * M1_STG;
        bar_expect(full + 8 * st, BM * BK * 2 + 2 * M8_TILE + SC_BLK);
        tma2d_evict(stg + M1_RAW, tmh, kb * BK, m0, full + 8 * st);
        bulk_g2s(stg + M1_B, WT + (long long)kb * (2 * M8_TILE), 2 * M8_TILE, full + 8 * st);
        bulk_g2s(base + M1_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M1_STAGES;
      bar_wait(aready + 8 * st, (kb / M1_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * M1_STG;
      const uint32_t b0_a = stg + M1_B;
      const uint32_t b1_a = stg + M1_B + M8_TILE;
      const uint32_t tsfa = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfb_lo = tm + 288 + (uint32_t)(st * 4);
      const uint32_t tsfb_hi = tm + 304 + (uint32_t)(st * 4);
      const uint32_t tsfb_inj = tm + 320 + (uint32_t)(st * 4);
      cp_sf_e(tsfa, sdesc_sf(stg + M1_SFA));
      cp_sf_e(tsfb_lo, sdesc_sf(b0_a + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_hi, sdesc_sf(b1_a + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_inj, sdesc_sf(b1_a + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      const uint64_t ad0 = kdesc(stg + M1_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M1_A, BM, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, ad0, kdesc(b0_a, S2_TN0, 0), id128_0, tsfa, tsfb_lo, acc0);
      mma_mxf8_e(tm + S2_TN0, ad0, kdesc(b1_a, S2_TN0, 0), id128_0, tsfa, tsfb_hi, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ad0, kdesc(b1_a + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa, tsfb_inj, acc0);
      mma_mxf8_e(tm, ad1, kdesc(b0_a, S2_TN0, 1), id128_1, tsfa, tsfb_lo, 1u);
      mma_mxf8_e(tm + S2_TN0, ad1, kdesc(b1_a, S2_TN0, 1), id128_1, tsfa, tsfb_hi, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ad1, kdesc(b1_a + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa, tsfb_inj, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4) {
    const int p = tid - 128, r = p & 127, kh = p >> 7, row = m0 + r;
    const bool ok = row < M;
    const int sfa_base = (r & 31) * 16 + (r >> 5) * 4;
    float ri[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
    if (ok && kh == 0) RINV[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M1_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + M1_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / M1_STAGES) & 1);
      const unsigned char* raw = sm + st * M1_STG + M1_RAW + r * 128;
      unsigned char* a = sm + st * M1_STG + M1_A;
      unsigned char* sfa = sm + st * M1_STG + M1_SFA;
      float f[32];
      float amax = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v = ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        f[8 * g + 0] = nrm(lo(v.x), rv, s0.x); f[8 * g + 1] = nrm(hi(v.x), rv, s0.y);
        f[8 * g + 2] = nrm(lo(v.y), rv, s0.z); f[8 * g + 3] = nrm(hi(v.y), rv, s0.w);
        f[8 * g + 4] = nrm(lo(v.z), rv, s1.x); f[8 * g + 5] = nrm(hi(v.z), rv, s1.y);
        f[8 * g + 6] = nrm(lo(v.w), rv, s1.z); f[8 * g + 7] = nrm(hi(v.w), rv, s1.w);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[8 * g + i]));
      }
      uint32_t e = 127u;
      float inv_s = 1.0f;
      if (ok && amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        e = min(max(e, 1u), 254u);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
      }
#pragma unroll
      for (int h16 = 0; h16 < 2; ++h16) {
        const int b0 = 16 * h16;
        uint32_t q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j] = f4_to_e4m3x4_hc(f[b0 + 4 * j + 0] * inv_s, f[b0 + 4 * j + 1] * inv_s,
                                 f[b0 + 4 * j + 2] * inv_s, f[b0 + 4 * j + 3] * inv_s);
        }
        *reinterpret_cast<uint4*>(a + off_fp8(BM, r, kh * 32 + b0)) = make_uint4(q[0], q[1], q[2], q[3]);
      }
      sfa[sfa_base + kh] = static_cast<uint8_t>(e);
      sfa[sfa_base + 2 + kh] = static_cast<uint8_t>(127u);
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        ACT[((long long)(rt * UKB + col0 / BK) * ACT_BLK + off(BM, r, col0 % BK)) / 16] = o;
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
#pragma unroll
        for (int i = 0; i < S; ++i) {
          if (LOW + i < N) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 512);
#endif
}

// 1-CTA-per-64-row standalone 516 TF MXFP8 down_d8 (zero writeback fusion, 1x H_strip TMA reads, 1x 8-warp normalizer!).
// Covers ALL 256 ACT + 16 INJ cols in 1 CTA -> 20 CTAs at S=1280 (1.0 exact Thor wave), 8 CTAs at S=512 (M1 ping-pong).
// Uses non-transposed H[64 live + 64 zero] x W_down so ACT and INJ both run on tcgen05 with 0 bit diffs vs down_mx8_1c,
// and 8 normalizer warps (2 warps/SMSP, 16 elems/thread + 1-op xor-1 amax shuffle) deliver 4x normalizer throughput/row!
// DIRECT_RINV=true consumes RINV_IN directly from wb_*_rinv_d8 (0 PSS reads, 0 rinv_of divs/sqrts, 0 RINV writes).
// Launching Grid=(tiles128 * 2, 1, 1) cleanly zeroes trailing odd half-tiles (m0 >= M) of ACT before upmix_d8!
template <bool DIRECT_RINV = false>
__device__ __forceinline__ void down_mx8_64_impl(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                                                 const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                 uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                                                 const float4* __restrict__ RINV_IN, float4* __restrict__ RINV_OUT,
                                                 int M, float eps, int N, const CUtensorMap* tmh64) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = blockIdx.x, m0 = rt_64 * BM64;
  if (m0 >= M) {
    // Trailing odd 64-row half-tile when Grid = tiles128 * 2 and 0 < (M % 128) <= 64:
    // cleanly zero this half-tile's ACT rows (2,048 uint4s) without touching TMEM/TMA/INJ!
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < UKB * 8 * BM64; idx += M64_THREADS) {
      const int kb_up = idx >> 9;
      const int kg = (idx >> 6) & 7;
      const int r_128 = r_off + (idx & 63);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t full = base + M64_BAR, aready = full + 8 * M64_STAGES, empty = aready + 8 * M64_STAGES;
  const uint32_t accf = empty + 8 * M64_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M64_BAR + 13 * 8);
  if (tid == 0) {
    for (int i = 0; i < M64_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 256);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows 64..127 of M64_A (1,024 uint4s across 4 stages) and set rows 64..127 of M64_SFA to 127u ONCE.
  for (int idx = tid; idx < M64_STAGES * 4 * 64; idx += M64_THREADS) {
    const int st = idx >> 8;
    const int kg = (idx >> 6) & 3;
    const int rr = 64 + (idx & 63);
    *reinterpret_cast<uint4*>(sm + st * M64_STG + M64_A + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < M64_STAGES * 32) {
    const int st = tid >> 5, rr = tid & 31;
    *reinterpret_cast<uint2*>(sm + st * M64_STG + M64_SFA + rr * 16 + 8) = make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 11) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;
  if (warp == 10) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % M64_STAGES;
        bar_wait(empty + 8 * st, ((kb / M64_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * M64_STG;
        bar_expect(full + 8 * st, BM64 * BK * 2 + 2 * M8_TILE + SC_BLK);
        tma2d_hint(stg + M64_RAW, tmh64, kb * BK, m0, full + 8 * st, pol_keep);
        bulk_g2s_hint(stg + M64_B, WT + (long long)kb * (2 * M8_TILE), 2 * M8_TILE, full + 8 * st, pol_keep);
        bulk_g2s(base + M64_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 11) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M64_STAGES;
      bar_wait(aready + 8 * st, (kb / M64_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * M64_STG;
      const uint32_t b0_a = stg + M64_B;
      const uint32_t b1_a = stg + M64_B + M8_TILE;
      const uint32_t tsfa = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfb_lo = tm + 288 + (uint32_t)(st * 4);
      const uint32_t tsfb_hi = tm + 304 + (uint32_t)(st * 4);
      const uint32_t tsfb_inj = tm + 320 + (uint32_t)(st * 4);
      cp_sf_e(tsfa, sdesc_sf(stg + M64_SFA));
      cp_sf_e(tsfb_lo, sdesc_sf(b0_a + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_hi, sdesc_sf(b1_a + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_inj, sdesc_sf(b1_a + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      const uint64_t ad0 = kdesc(stg + M64_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M64_A, BM, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, ad0, kdesc(b0_a, S2_TN0, 0), id128_0, tsfa, tsfb_lo, acc0);
      mma_mxf8_e(tm + S2_TN0, ad0, kdesc(b1_a, S2_TN0, 0), id128_0, tsfa, tsfb_hi, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ad0, kdesc(b1_a + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa, tsfb_inj, acc0);
      mma_mxf8_e(tm, ad1, kdesc(b0_a, S2_TN0, 1), id128_1, tsfa, tsfb_lo, 1u);
      mma_mxf8_e(tm + S2_TN0, ad1, kdesc(b1_a, S2_TN0, 1), id128_1, tsfa, tsfb_hi, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ad1, kdesc(b1_a + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa, tsfb_inj, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 2) {
    // 8 normalizer warps (256 threads = 2 warps/SMSP): ZERO-bank-conflict lane mapping!
    // kh is warp-uniform (0 or 1); lanes 0..15 hold sub=0 (rows r0..r0+15), lanes 16..31 hold sub=1 (rows r0..r0+15).
    // -> M64_SC reads disjoint banks (0..3 vs 16..19), M64_RAW & M64_A access 8 consecutive rows per 8-lane wavefront = 0 bank conflicts!
    const int p = tid - 64;
    const int nwarp = p >> 5, nlane = p & 31;
    const int kh = nwarp & 1, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = ((nwarp >> 1) << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int sfa_base = (r & 31) * 16 + (r >> 5) * 4;
    float ri[4];
    if constexpr (DIRECT_RINV) {
      const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      ri[0] = ri4.x;
      ri[1] = ri4.y;
      ri[2] = ri4.z;
      ri[3] = ri4.w;
    } else {
#pragma unroll
      for (int s = 0; s < 4; ++s) ri[s] = ok ? rinv_of(PSS, row, s, eps) : 0.0f;
      if (ok && q16 == 0) RINV_OUT[row] = make_float4(ri[0], ri[1], ri[2], ri[3]);
    }
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M64_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + M64_SC + st * SC_BLK) + q16 * 4;
      bar_wait(full + 8 * st, (kb / M64_STAGES) & 1);
      const unsigned char* raw = sm + st * M64_STG + M64_RAW + r * 128;
      unsigned char* a = sm + st * M64_STG + M64_A;
      unsigned char* sfa = sm + st * M64_STG + M64_SFA;
      float f[16];
      float amax = 0.0f;
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        const uint4 v =
            ok ? *reinterpret_cast<const uint4*>(raw + (((q16 * 2 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        f[8 * g + 0] = nrm(lo(v.x), rv, s0.x); f[8 * g + 1] = nrm(hi(v.x), rv, s0.y);
        f[8 * g + 2] = nrm(lo(v.y), rv, s0.z); f[8 * g + 3] = nrm(hi(v.y), rv, s0.w);
        f[8 * g + 4] = nrm(lo(v.z), rv, s1.x); f[8 * g + 5] = nrm(hi(v.z), rv, s1.y);
        f[8 * g + 6] = nrm(lo(v.w), rv, s1.z); f[8 * g + 7] = nrm(hi(v.w), rv, s1.w);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[8 * g + i]));
      }
      // Combine amax across the (sub=0, sub=1) pair (lanes nlane vs nlane^16) owning the 32-element MXFP8 block.
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
      uint32_t e = 127u;
      float inv_s = 1.0f;
      if (ok && amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        e = min(max(e, 1u), 254u);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
      }
      uint32_t q[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        q[j] = f4_to_e4m3x4_hc(f[4 * j + 0] * inv_s, f[4 * j + 1] * inv_s, f[4 * j + 2] * inv_s, f[4 * j + 3] * inv_s);
      }
      *reinterpret_cast<uint4*>(a + off_fp8(BM, r, q16 * 16)) = make_uint4(q[0], q[1], q[2], q[3]);
      if (sub == 0) {
        sfa[sfa_base + kh] = static_cast<uint8_t>(e);
        sfa[sfa_base + 2 + kh] = static_cast<uint8_t>(127u);
      }
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else {
    // Epilogue warps 0..1: warp 0 -> TMEM lanes 0..31 (rows 0..31), warp 1 -> TMEM lanes 32..63 (rows 32..63).
    // Writes directly into upmix_d8's BM=128 ACT layout (zero SMEM transpose, 0 bit diffs on ACT & INJ!).
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = rbf(__fmul_rn(rbf(__uint_as_float(u[8 * g + i])), 0.25f));
        uint4 o;
        o.x = pack(rbf(tf_silu(v[0])), rbf(tf_silu(v[1])));
        o.y = pack(rbf(tf_silu(v[2])), rbf(tf_silu(v[3])));
        o.z = pack(rbf(tf_silu(v[4])), rbf(tf_silu(v[5])));
        o.w = pack(rbf(tf_silu(v[6])), rbf(tf_silu(v[7])));
        uint4* act_dst = ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16;
        if constexpr (DIRECT_RINV) {
          st_l2_hint_v4(act_dst, o, pol_keep);
        } else {
          *act_dst = o;
        }
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          *reinterpret_cast<uint2*>(INJ + (long long)row * S) = make_uint2(pack(g[0], g[1]), pack(g[2], g[3]));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 11) tm_dealloc(tm, 512);
#endif
}

// 2-CTA N-split per 64-row MXFP8 down_d8 (__cluster_dims__(2, 1, 1), BM64=64 rows, N=128 cols/CTA, 2 CTAs/SM, 256 TMEM cols).
// Launches Grid=(tiles128 * 4, 1, 1): cluster pair (ct=0, ct=1) shares identical (rt_64, m0), so CTA 0 TMA-multicasts
// RAW (H) + SCALE once to both CTAs (2x->1x L2 H/SCALE reads, 0% redundant H traffic!), warp-elected aready (8 vs 256),
// warp-11 overlaps b_ready + cp_sf_e(tsfb) behind normalizers, and epilogue uses f2bf2 + streaming INJ stores (0 bit diffs!).
__device__ __forceinline__ void down_mx8_64_s2_impl(const __nv_bfloat16* __restrict__ H,
                                                    const float4* __restrict__ RINV_IN,
                                                    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                    uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M,
                                                    int N, const CUtensorMap* tmh64) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = blockIdx.x >> 1, ct = blockIdx.x & 1, m0 = rt_64 * BM64;
  if (m0 >= M) {
    // Trailing odd 64-row half-tile (cluster-uniform m0): zero this ct's 128 ACT columns without touching TMEM/TMA/INJ!
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < 2 * 8 * BM64; idx += M64_THREADS) {
      const int kb_up = ct * 2 + (idx >> 9);
      const int kg = (idx >> 6) & 7;
      const int r_128 = r_off + (idx & 63);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uint32_t cta = cluster_rank();
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + M64S2_BAR;
  const uint32_t b_ready = raw_ready + 8 * M64S2_STAGES;
  const uint32_t aready = b_ready + 8 * M64S2_STAGES;
  const uint32_t empty = aready + 8 * M64S2_STAGES;
  const uint32_t accf = empty + 8 * M64S2_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M64S2_BAR + 17 * 8);
  if (tid == 0) {
    const uint32_t empty_cnt = (cta == 0u) ? 2u : 1u;
    for (int i = 0; i < M64S2_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 8);
      bar_init(empty + 8 * i, empty_cnt);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows 64..127 of M64S2_A and pre-fill ALL 512 B of M64S2_SFA with neutral 127u ONCE (avoids 128 redundant writes).
  for (int idx = tid; idx < M64S2_STAGES * 4 * 64; idx += M64_THREADS) {
    const int st = idx >> 8;
    const int kg = (idx >> 6) & 3;
    const int rr = 64 + (idx & 63);
    *reinterpret_cast<uint4*>(sm + st * M64S2_STG + M64S2_A + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < M64S2_STAGES * 32) {
    const int st = tid >> 5, rr = tid & 31;
    *reinterpret_cast<uint4*>(sm + st * M64S2_STG + M64S2_SFA + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 11) tm_alloc(su32(slot), 256);
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 1) && (N > LOW);
  if (warp == 10) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      if (cta == 0u) {
        constexpr uint32_t tx_raw = BM64 * BK * 2 + SC_BLK;
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M64S2_STAGES;
          bar_wait(empty + 8 * st, ((kb / M64S2_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M64S2_STG;
          const uint32_t rb = raw_ready + 8 * st;
          // CTA 0 multicasts RAW+SC to BOTH CTAs (1x L2 read per 64-row tile), then loads CTA 0's local W_down (B).
          bar_expect_cluster(mapa_u32(rb, 0u), tx_raw);
          bar_expect_cluster(mapa_u32(rb, 1u), tx_raw);
          tma2d_mcast(stg + M64S2_RAW, tmh64, kb * BK, m0, rb, 0x3u, pol_keep);
          bulk_mcast(base + M64S2_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, rb, 0x3u, pol_keep);
          bar_expect(b_ready + 8 * st, M8_TILE);
          bulk_g2s_hint(stg + M64S2_B, WT + (long long)(kb * 2 + ct) * M8_TILE, M8_TILE, b_ready + 8 * st, pol_keep);
        }
      } else {
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M64S2_STAGES;
          bar_wait(empty + 8 * st, ((kb / M64S2_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M64S2_STG;
          bar_expect(b_ready + 8 * st, M8_TILE);
          bulk_g2s_hint(stg + M64S2_B, WT + (long long)(kb * 2 + ct) * M8_TILE, M8_TILE, b_ready + 8 * st, pol_keep);
        }
      }
    }
  } else if (warp == 11) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M64S2_STAGES;
      const uint32_t ph = (uint32_t)((kb / M64S2_STAGES) & 1);
      const uint32_t stg = base + st * M64S2_STG;
      const uint32_t b_a = stg + M64S2_B;
      const uint32_t tsfa = tm + 144 + (uint32_t)(st * 4);
      const uint32_t tsfb0 = tm + 160 + (uint32_t)(st * 4);
      const uint32_t tsfb1 = tm + 176 + (uint32_t)(st * 4);
      // Wait b_ready FIRST so cp_sf_e(tsfb0/tsfb1) runs overlapped while normalizer warps 2..9 normalize RAW -> A!
      bar_wait(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb0, sdesc_sf(b_a + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb1, sdesc_sf(b_a + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa, sdesc_sf(stg + M64S2_SFA));
      const uint64_t ad0 = kdesc(stg + M64S2_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M64S2_A, BM, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, ad0, kdesc(b_a, S2_TN0, 0), id128_0, tsfa, tsfb0, acc0);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad0, kdesc(b_a + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa, tsfb1, acc0);
      mma_mxf8_e(tm, ad1, kdesc(b_a, S2_TN0, 1), id128_1, tsfa, tsfb0, 1u);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad1, kdesc(b_a + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa, tsfb1, 1u);
      commit_e(empty + 8 * st);
      if (cta == 1u) commit_e(mapa_u32(empty + 8 * st, 0u));
    }
    commit_e(accf);
  } else if (warp >= 2) {
    // 8 normalizer warps: ZERO-bank-conflict lane mapping (kh warp-uniform, sub=nlane>>4, r=16*(nwarp>>1)+(nlane&15)).
    const int p = tid - 64;
    const int nwarp = p >> 5, nlane = p & 31;
    const int kh = nwarp & 1, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = ((nwarp >> 1) << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int raw_off0 = M64S2_RAW + r * 128 + (((q16 * 2 + 0) ^ (r & 7)) << 4);
    const int raw_off1 = M64S2_RAW + r * 128 + (((q16 * 2 + 1) ^ (r & 7)) << 4);
    const int a_off = M64S2_A + (int)off_fp8(BM, r, q16 * 16);
    const int sfa_off = M64S2_SFA + (r & 31) * 16 + (r >> 5) * 4 + kh;
    const unsigned char* const sc_base = sm + M64S2_SC + q16 * 64;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < PERS; ++kp) {
        const int kb = sx * PERS + kp;
        const int st = kb & 3;
        bar_wait(raw_ready + 8 * st, (uint32_t)((kb >> 2) & 1));
        unsigned char* const stg_p = sm + st * M64S2_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sc_base + st * SC_BLK);
        const uint4 v0 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 v1 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off1) : make_uint4(0u, 0u, 0u, 0u);
        const float4 s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        const float f0 = nrm(lo(v0.x), rv, s0.x), f1 = nrm(hi(v0.x), rv, s0.y);
        const float f2 = nrm(lo(v0.y), rv, s0.z), f3 = nrm(hi(v0.y), rv, s0.w);
        const float f4 = nrm(lo(v0.z), rv, s1.x), f5 = nrm(hi(v0.z), rv, s1.y);
        const float f6 = nrm(lo(v0.w), rv, s1.z), f7 = nrm(hi(v0.w), rv, s1.w);
        const float f8 = nrm(lo(v1.x), rv, s2.x), f9 = nrm(hi(v1.x), rv, s2.y);
        const float f10 = nrm(lo(v1.y), rv, s2.z), f11 = nrm(hi(v1.y), rv, s2.w);
        const float f12 = nrm(lo(v1.z), rv, s3.x), f13 = nrm(hi(v1.z), rv, s3.y);
        const float f14 = nrm(lo(v1.w), rv, s3.z), f15 = nrm(hi(v1.w), rv, s3.w);
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        const float m2_ = fmaxf(fmaxf(fabsf(f8), fabsf(f9)), fmaxf(fabsf(f10), fabsf(f11)));
        const float m3_ = fmaxf(fmaxf(fabsf(f12), fabsf(f13)), fmaxf(fabsf(f14), fabsf(f15)));
        float amax = fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint4*>(stg_p + a_off) =
            make_uint4(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s),
                       f4_to_e4m3x4_hc(f8 * inv_s, f9 * inv_s, f10 * inv_s, f11 * inv_s),
                       f4_to_e4m3x4_hc(f12 * inv_s, f13 * inv_s, f14 * inv_s, f15 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
  } else {
    // Epilogue warps 0..1: HALF the columns (128 cols -> 4 x ld32) per CTA + 2 CTAs/SM -> all 4 SMSPs busy!
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 4; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = ct * S2_TN0 + 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S2_TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  tc_after();
  if (warp == 11) {
    __syncwarp();
    tm_dealloc(tm, 256);
  }
#endif
}

// 4-CTA N-split per 64-row MXFP8 down_d8 (__cluster_dims__(2, 1, 1), BM64=64 rows, N=64 cols/CTA, 2 CTAs/SM, 128 TMEM cols).
// Launches Grid=(tiles128 * 8, 1, 1): cluster pair (ct_sub=0, ct_sub=1) shares identical (rt_64, m0, ct_hi), halving
// H + SCALE L2 TMA traffic (4x->2x, -85.3 GB L2!), overlapping SFB0 shift + cp_sf_e(tsfb) behind normalizers, 0 bit diffs!
__device__ __forceinline__ void down_mx8_64_s4_impl(const __nv_bfloat16* __restrict__ H,
                                                    const float4* __restrict__ RINV_IN,
                                                    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                    uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M,
                                                    int N, const CUtensorMap* tmh64) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = blockIdx.x >> 2, ct = blockIdx.x & 3, m0 = rt_64 * BM64;
  const int ct_hi = ct >> 1, ct_sub = ct & 1;
  if (m0 >= M) {
    // Trailing odd 64-row half-tile (cluster-uniform m0): zero this ct's 64 ACT columns (kb_up == ct) cleanly!
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < 8 * BM64; idx += M64_THREADS) {
      const int kg = idx >> 6;
      const int r_128 = r_off + (idx & 63);
      ACT[(long long)(rt_128 * UKB + ct) * (ACT_BLK / 16) + (long long)kg * BM + r_128] = make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uint32_t cta = cluster_rank();
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + M64S4_BAR;
  const uint32_t b_ready = raw_ready + 8 * M64S4_STAGES;
  const uint32_t aready = b_ready + 8 * M64S4_STAGES;
  const uint32_t empty = aready + 8 * M64S4_STAGES;
  const uint32_t accf = empty + 8 * M64S4_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M64S4_BAR + 17 * 8);
  if (tid == 0) {
    const uint32_t empty_cnt = (cta == 0u) ? 2u : 1u;
    for (int i = 0; i < M64S4_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 8);
      bar_init(empty + 8 * i, empty_cnt);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int idx = tid; idx < M64S4_STAGES * 4 * 64; idx += M64_THREADS) {
    const int st = idx >> 8;
    const int kg = (idx >> 6) & 3;
    const int rr = 64 + (idx & 63);
    *reinterpret_cast<uint4*>(sm + st * M64S4_STG + M64S4_A + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < M64S4_STAGES * 32) {
    const int st = tid >> 5, rr = tid & 31;
    *reinterpret_cast<uint4*>(sm + st * M64S4_STG + M64S4_SFA + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 11) tm_alloc(su32(slot), 128);
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 3) && (N > LOW);
  if (warp == 10) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      const uint32_t b_bytes = M64S4_B0_BYTES + M8_SF_BYTES + (do_inj ? (M8_B1_BYTES + M8_SF_BYTES) : 0u);
      if (cta == 0u) {
        constexpr uint32_t tx_raw = BM64 * BK * 2 + SC_BLK;
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M64S4_STAGES;
          bar_wait(empty + 8 * st, ((kb / M64S4_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M64S4_STG;
          const uint32_t rb = raw_ready + 8 * st;
          // CTA 0 multicasts RAW+SC to BOTH CTAs in the cluster pair, halving H+SCALE L2 TMA reads (4x -> 2x)!
          bar_expect_cluster(mapa_u32(rb, 0u), tx_raw);
          bar_expect_cluster(mapa_u32(rb, 1u), tx_raw);
          tma2d_mcast(stg + M64S4_RAW, tmh64, kb * BK, m0, rb, 0x3u, pol_keep);
          bulk_mcast(base + M64S4_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, rb, 0x3u, pol_keep);
          bar_expect(b_ready + 8 * st, b_bytes);
          const uint8_t* blk = WT + (long long)(kb * 2 + ct_hi) * M8_TILE;
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) {
            bulk_g2s_hint(stg + M64S4_B0 + kc * 1024, blk + kc * 2048, 1024, b_ready + 8 * st, pol_keep);
          }
          bulk_g2s_hint(stg + M64S4_SFB0, blk + M8_B0_BYTES + M8_B1_BYTES, M8_SF_BYTES, b_ready + 8 * st, pol_keep);
        }
      } else {
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M64S4_STAGES;
          bar_wait(empty + 8 * st, ((kb / M64S4_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M64S4_STG;
          bar_expect(b_ready + 8 * st, b_bytes);
          const uint8_t* blk = WT + (long long)(kb * 2 + ct_hi) * M8_TILE;
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) {
            bulk_g2s_hint(stg + M64S4_B0 + kc * 1024, blk + kc * 2048 + 1024, 1024, b_ready + 8 * st, pol_keep);
          }
          bulk_g2s_hint(stg + M64S4_SFB0, blk + M8_B0_BYTES + M8_B1_BYTES, M8_SF_BYTES, b_ready + 8 * st, pol_keep);
          if (do_inj) {
            bulk_g2s_hint(stg + M64S4_B1, blk + M8_B0_BYTES, M8_B1_BYTES, b_ready + 8 * st, pol_keep);
            bulk_g2s_hint(stg + M64S4_SFB1, blk + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES, M8_SF_BYTES,
                          b_ready + 8 * st, pol_keep);
          }
        }
      }
    }
  } else if (warp == 11) {
    const uint32_t id64_0 = idesc_mxf8(S4_TN0, 0), id64_1 = idesc_mxf8(S4_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M64S4_STAGES;
      const uint32_t ph = (uint32_t)((kb / M64S4_STAGES) & 1);
      const uint32_t stg = base + st * M64S4_STG;
      const uint32_t tsfa = tm + 80 + (uint32_t)(st * 4);
      const uint32_t tsfb0 = tm + 96 + (uint32_t)(st * 4);
      const uint32_t tsfb1 = tm + 112 + (uint32_t)(st * 4);
      // Wait b_ready FIRST: hide SFB0 shift + cp_sf_e(tsfb0/tsfb1) 100% behind normalizer warps 2..9!
      bar_wait(b_ready + 8 * st, ph);
      if (ct_sub == 1) {
        // Shift rows 64..127 of SFB0 (bytes 8..15) down into rows 0..63 (bytes 0..7) for N=64 tcgen05.mma!
        uint2* sp = reinterpret_cast<uint2*>(sm + st * M64S4_STG + M64S4_SFB0 + lane * 16);
        sp[0] = sp[1];
        __syncwarp();
        proxy_fence();
      }
      tc_after();
      cp_sf_e(tsfb0, sdesc_sf(stg + M64S4_SFB0));
      if (do_inj) cp_sf_e(tsfb1, sdesc_sf(stg + M64S4_SFB1));
      bar_wait(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa, sdesc_sf(stg + M64S4_SFA));
      const uint64_t ad0 = kdesc(stg + M64S4_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M64S4_A, BM, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, ad0, kdesc(stg + M64S4_B0, S4_TN0, 0), id64_0, tsfa, tsfb0, acc0);
      if (do_inj) mma_mxf8_e(tm + S4_TN0, ad0, kdesc(stg + M64S4_B1, S2_TN1, 0), id16_0, tsfa, tsfb1, acc0);
      mma_mxf8_e(tm, ad1, kdesc(stg + M64S4_B0, S4_TN0, 1), id64_1, tsfa, tsfb0, 1u);
      if (do_inj) mma_mxf8_e(tm + S4_TN0, ad1, kdesc(stg + M64S4_B1, S2_TN1, 1), id16_1, tsfa, tsfb1, 1u);
      commit_e(empty + 8 * st);
      if (cta == 1u) commit_e(mapa_u32(empty + 8 * st, 0u));
    }
    commit_e(accf);
  } else if (warp >= 2) {
    const int p = tid - 64;
    const int nwarp = p >> 5, nlane = p & 31;
    const int kh = nwarp & 1, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = ((nwarp >> 1) << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int raw_off0 = M64S4_RAW + r * 128 + (((q16 * 2 + 0) ^ (r & 7)) << 4);
    const int raw_off1 = M64S4_RAW + r * 128 + (((q16 * 2 + 1) ^ (r & 7)) << 4);
    const int a_off = M64S4_A + (int)off_fp8(BM, r, q16 * 16);
    const int sfa_off = M64S4_SFA + (r & 31) * 16 + (r >> 5) * 4 + kh;
    const unsigned char* const sc_base = sm + M64S4_SC + q16 * 64;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < PERS; ++kp) {
        const int kb = sx * PERS + kp;
        const int st = kb & 3;
        bar_wait(raw_ready + 8 * st, (uint32_t)((kb >> 2) & 1));
        unsigned char* const stg_p = sm + st * M64S4_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sc_base + st * SC_BLK);
        const uint4 v0 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 v1 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off1) : make_uint4(0u, 0u, 0u, 0u);
        const float4 s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        const float f0 = nrm(lo(v0.x), rv, s0.x), f1 = nrm(hi(v0.x), rv, s0.y);
        const float f2 = nrm(lo(v0.y), rv, s0.z), f3 = nrm(hi(v0.y), rv, s0.w);
        const float f4 = nrm(lo(v0.z), rv, s1.x), f5 = nrm(hi(v0.z), rv, s1.y);
        const float f6 = nrm(lo(v0.w), rv, s1.z), f7 = nrm(hi(v0.w), rv, s1.w);
        const float f8 = nrm(lo(v1.x), rv, s2.x), f9 = nrm(hi(v1.x), rv, s2.y);
        const float f10 = nrm(lo(v1.y), rv, s2.z), f11 = nrm(hi(v1.y), rv, s2.w);
        const float f12 = nrm(lo(v1.z), rv, s3.x), f13 = nrm(hi(v1.z), rv, s3.y);
        const float f14 = nrm(lo(v1.w), rv, s3.z), f15 = nrm(hi(v1.w), rv, s3.w);
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        const float m2_ = fmaxf(fmaxf(fabsf(f8), fabsf(f9)), fmaxf(fabsf(f10), fabsf(f11)));
        const float m3_ = fmaxf(fmaxf(fabsf(f12), fabsf(f13)), fmaxf(fabsf(f14), fabsf(f15)));
        float amax = fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint4*>(stg_p + a_off) =
            make_uint4(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s),
                       f4_to_e4m3x4_hc(f8 * inv_s, f9 * inv_s, f10 * inv_s, f11 * inv_s),
                       f4_to_e4m3x4_hc(f12 * inv_s, f13 * inv_s, f14 * inv_s, f15 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
  } else {
    // Epilogue warps 0..1: 64 cols (2 x ld32) -> maps 1-to-1 to kb_up == ct!
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 2; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col_bk = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + ct) * ACT_BLK + off(BM, r_128, col_bk)) / 16, o, pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S4_TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  tc_after();
  if (warp == 11) {
    __syncwarp();
    tm_dealloc(tm, 128);
  }
#endif
}

// V15-P2b: 2-CTA Cluster Direct-MXFP8 down_d8 (__cluster_dims__(2,1,1), BM=128, N=64/CTA, K_STAGE=128, 3 stages, 192 threads).
// Launches Grid=(tiles128 * 4, 1, 1): 20 CTAs @ S=640 (1.000 exact Thor wave!), 40 CTAs @ S=1280 (2 CTAs/SM!).
// Zero normalizer warps: CTA 0 TMA-multicasts L2-hot H_MX8 (16 KiB) + H_SF (512 B) to both CTAs; warp 5 merges
// kb_even + kb_odd SFB0/SFB1 via 2x __byte_perm(..., 0x5410u) and fires 4x mma_mxf8_e per K128 stage (0 bit diffs!).
__device__ __forceinline__ void down_from_mx8_s4_impl(const uint8_t* __restrict__ H_SF,
                                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                                      __nv_bfloat16* __restrict__ INJ, int M, int N,
                                                      const CUtensorMap* tmh_mx8) {
#if TF_TH_TC
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x >> 2, ct = blockIdx.x & 3, m0 = rt * BM;
  const int ct_hi = ct >> 1, ct_sub = ct & 1;
  const uint32_t cta = cluster_rank();
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t a_ready = base + F8_BAR;
  const uint32_t b_ready = a_ready + 8 * F8_STAGES;
  const uint32_t empty = b_ready + 8 * F8_STAGES;
  const uint32_t accf = empty + 8 * F8_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + F8_BAR + (3 * F8_STAGES + 1) * 8);
  if (tid == 0) {
    const uint32_t empty_cnt = (cta == 0u) ? 2u : 1u;
    for (int i = 0; i < F8_STAGES; ++i) {
      bar_init(a_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(empty + 8 * i, empty_cnt);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 5) tm_alloc(su32(slot), 128);
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 3) && (N > LOW);

  if (warp == 4) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      constexpr uint32_t tx_a = F8_A_BYTES + M8_SF_BYTES;
      const uint32_t b_bytes = F8_B0_BYTES + 2 * M8_SF_BYTES + (do_inj ? (F8_B1_BYTES + 2 * M8_SF_BYTES) : 0u);
      const int b0_sub_off = ct_sub * 1024;
      for (int k128 = 0; k128 < F8_NK128; ++k128) {
        const int st = k128 % F8_STAGES;
        bar_wait(empty + 8 * st, ((k128 / F8_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * F8_STG;
        if (cta == 0u) {
          const uint32_t ab = a_ready + 8 * st;
          bar_expect_cluster(mapa_u32(ab, 0u), tx_a);
          bar_expect_cluster(mapa_u32(ab, 1u), tx_a);
          tma2d_mcast(stg + F8_A, tmh_mx8, k128 * F8_KST, m0, ab, 0x3u, pol_keep);
          bulk_mcast(stg + F8_SFA, H_SF + ((long long)rt * F8_NK128 + k128) * M8_SF_BYTES, M8_SF_BYTES, ab, 0x3u,
                     pol_keep);
        }
        const uint32_t bb = b_ready + 8 * st;
        bar_expect(bb, b_bytes);
        const int kb_e = k128 * 2;
        const uint8_t* const blk_e = WT + (long long)(kb_e * 2 + ct_hi) * M8_TILE;
        const uint8_t* const blk_o = WT + (long long)((kb_e + 1) * 2 + ct_hi) * M8_TILE;
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          bulk_g2s_hint(stg + F8_B0 + kc * 1024, blk_e + kc * 2048 + b0_sub_off, 1024, bb, pol_keep);
        }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) {
          bulk_g2s_hint(stg + F8_B0 + 4096 + kc * 1024, blk_o + kc * 2048 + b0_sub_off, 1024, bb, pol_keep);
        }
        bulk_g2s_hint(stg + F8_SFB0_E, blk_e + M8_B0_BYTES + M8_B1_BYTES, M8_SF_BYTES, bb, pol_keep);
        bulk_g2s_hint(stg + F8_SFB0_O, blk_o + M8_B0_BYTES + M8_B1_BYTES, M8_SF_BYTES, bb, pol_keep);
        if (do_inj) {
          bulk_g2s_hint(stg + F8_B1, blk_e + M8_B0_BYTES, M8_B1_BYTES, bb, pol_keep);
          bulk_g2s_hint(stg + F8_B1 + M8_B1_BYTES, blk_o + M8_B0_BYTES, M8_B1_BYTES, bb, pol_keep);
          bulk_g2s_hint(stg + F8_SFB1_E, blk_e + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES, M8_SF_BYTES, bb, pol_keep);
          bulk_g2s_hint(stg + F8_SFB1_O, blk_o + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES, M8_SF_BYTES, bb, pol_keep);
        }
      }
    }
  } else if (warp == 5) {
    const uint32_t id64[4] = {idesc_mxf8(S4_TN0, 0), idesc_mxf8(S4_TN0, 1), idesc_mxf8(S4_TN0, 2),
                              idesc_mxf8(S4_TN0, 3)};
    const uint32_t id16[4] = {idesc_mxf8(S2_TN1, 0), idesc_mxf8(S2_TN1, 1), idesc_mxf8(S2_TN1, 2),
                              idesc_mxf8(S2_TN1, 3)};
    for (int k128 = 0; k128 < F8_NK128; ++k128) {
      const int st = k128 % F8_STAGES;
      const uint32_t ph = (uint32_t)((k128 / F8_STAGES) & 1);
      const uint32_t stg = base + st * F8_STG;
      unsigned char* const stg_p = sm + st * F8_STG;
      const uint32_t tsfa = tm + 80 + (uint32_t)(st * 4);
      const uint32_t tsfb0 = tm + 96 + (uint32_t)(st * 4);
      const uint32_t tsfb1 = tm + 112 + (uint32_t)(st * 4);

      bar_wait(b_ready + 8 * st, ph);
      // Merge kb_even (bytes 0..1) + kb_odd (bytes 2..3) into one 4-step SfAtom, shifting rows 64..127 -> 0..63 if ct_sub==1.
      {
        const uint4 ve = *reinterpret_cast<const uint4*>(stg_p + F8_SFB0_E + lane * 16);
        const uint4 vo = *reinterpret_cast<const uint4*>(stg_p + F8_SFB0_O + lane * 16);
        const uint32_t m0_ = (ct_sub == 0) ? __byte_perm(ve.x, vo.x, 0x5410u) : __byte_perm(ve.z, vo.z, 0x5410u);
        const uint32_t m1_ = (ct_sub == 0) ? __byte_perm(ve.y, vo.y, 0x5410u) : __byte_perm(ve.w, vo.w, 0x5410u);
        *reinterpret_cast<uint4*>(stg_p + F8_SFB0_E + lane * 16) = make_uint4(m0_, m1_, 0x7f7f7f7fu, 0x7f7f7f7fu);
        if (do_inj) {
          const uint32_t ie = *reinterpret_cast<const uint32_t*>(stg_p + F8_SFB1_E + lane * 16);
          const uint32_t io = *reinterpret_cast<const uint32_t*>(stg_p + F8_SFB1_O + lane * 16);
          *reinterpret_cast<uint4*>(stg_p + F8_SFB1_E + lane * 16) =
              make_uint4(__byte_perm(ie, io, 0x5410u), 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
        }
        __syncwarp();
        proxy_fence();
      }
      tc_after();
      cp_sf_e(tsfb0, sdesc_sf(stg + F8_SFB0_E));
      if (do_inj) cp_sf_e(tsfb1, sdesc_sf(stg + F8_SFB1_E));

      bar_wait(a_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa, sdesc_sf(stg + F8_SFA));
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint64_t ad = sdesc128_km(stg + F8_A + (uint32_t)(s * 32));
        const uint32_t acc = (k128 > 0 || s > 0) ? 1u : 0u;
        mma_mxf8_e(tm, ad, kdesc(stg + F8_B0, S4_TN0, s), id64[s], tsfa, tsfb0, acc);
        if (do_inj) mma_mxf8_e(tm + S4_TN0, ad, kdesc(stg + F8_B1, S2_TN1, s), id16[s], tsfa, tsfb1, acc);
      }
      commit_e(empty + 8 * st);
      if (cta == 1u) commit_e(mapa_u32(empty + 8 * st, 0u));
    }
    commit_e(accf);
  } else {
    // Epilogue warps 0..3: 128 rows (warp*32 + lane = r), 64 cols (2 x ld32) -> maps 1-to-1 to kb_up == ct!
    const int r = tid, row = m0 + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 2; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col_bk = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt * UKB + ct) * ACT_BLK + off(BM, r, col_bk)) / 16, o, pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S4_TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  tc_after();
  if (warp == 5) {
    __syncwarp();
    tm_dealloc(tm, 128);
  }
#endif
}

// V17-B3: 1-CTA Zero-Normalizer K128 Full-Width Direct-MXFP8 down_d8 (BM_ACT in {32, 64}, ALL 256+16 cols, 0 norm warps!).
// Eliminates 16 normalizer warps, eliminates bar_wait(raw_ready) BF16 H stalls, and discards consumed H_MX8 lines from L2!
template <int BM_ACT, bool DISCARD_L2>
__device__ __forceinline__ void down_from_mx8_1c_impl(const uint8_t* __restrict__ H_MX8,
                                                      const uint8_t* __restrict__ H_SF,
                                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                                      __nv_bfloat16* __restrict__ INJ, int M, int N,
                                                      const CUtensorMap* tmh_mx8) {
#if TF_TH_TC
  static_assert(BM_ACT == 32 || BM_ACT == 64, "BM_ACT must be 32 or 64");
  constexpr int EPI_WARPS = BM_ACT / 32;
  constexpr int W_TMA = EPI_WARPS;
  constexpr int W_SFA = EPI_WARPS + 1;
  constexpr int W_MMA = EPI_WARPS + 2;
  constexpr int THREADS = (EPI_WARPS + 3) * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_act = blockIdx.x, m0 = rt_act * BM_ACT;
  if (m0 >= M) {
    const int rt_128 = (BM_ACT == 32) ? (rt_act >> 2) : (rt_act >> 1);
    const int r_off = (BM_ACT == 32) ? ((rt_act & 3) << 5) : ((rt_act & 1) << 6);
    for (int idx = tid; idx < UKB * 8 * BM_ACT; idx += THREADS) {
      const int kb_up = idx / (8 * BM_ACT);
      const int rem = idx - kb_up * (8 * BM_ACT);
      const int kg = rem / BM_ACT;
      const int r_128 = r_off + (rem - kg * BM_ACT);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t a_ready = base + FM_BAR;
  const uint32_t sfa_ready = a_ready + 8 * FM_STAGES;
  const uint32_t b_ready = sfa_ready + 8 * FM_STAGES;
  const uint32_t empty = b_ready + 8 * FM_STAGES;
  const uint32_t accf = empty + 8 * FM_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + FM_BAR + (4 * FM_STAGES + 1) * 8);
  if (tid == 0) {
    for (int i = 0; i < FM_STAGES; ++i) {
      bar_init(a_ready + 8 * i, 1);
      bar_init(sfa_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows BM_ACT..127 of FM_A across all 3 stages ONCE (128B per row = 8 uint4s/row).
  constexpr int PAD_ROWS = BM - BM_ACT;
  for (int idx = tid; idx < FM_STAGES * PAD_ROWS * 8; idx += THREADS) {
    const int st = idx / (PAD_ROWS * 8);
    const int rem = idx - st * (PAD_ROWS * 8);
    const int rr = BM_ACT + (rem >> 3);
    const int v = rem & 7;
    *reinterpret_cast<uint4*>(sm + st * FM_STG + FM_A + rr * 128 + v * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  // Pre-fill FM_SFA_E and FM_SFA_O (512B each = 32 uint4s) with 0x7f7f7f7f across all 3 stages ONCE.
  for (int idx = tid; idx < FM_STAGES * 64; idx += THREADS) {
    const int st = idx >> 6;
    const int half = (idx >> 5) & 1;
    const int rr = idx & 31;
    const int sfa_base = (half == 0) ? FM_SFA_E : FM_SFA_O;
    *reinterpret_cast<uint4*>(sm + st * FM_STG + sfa_base + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == W_MMA) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;

  if (warp == W_TMA) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      const uint64_t pol_evict = evict_first();
      constexpr uint32_t tx_a = BM_ACT * F8_KST;
      constexpr uint32_t tx_b = 4 * M8_TILE;
      for (int k128 = 0; k128 < F8_NK128; ++k128) {
        const int st = k128 % FM_STAGES;
        bar_wait(empty + 8 * st, (uint32_t)(((k128 / FM_STAGES) & 1) ^ 1));
        const uint32_t stg = base + st * FM_STG;
        bar_expect(a_ready + 8 * st, tx_a);
        tma2d_hint(stg + FM_A, tmh_mx8, k128 * F8_KST, m0, a_ready + 8 * st, pol_evict);
        bar_expect(b_ready + 8 * st, tx_b);
        bulk_g2s_hint(stg + FM_B, WT + (long long)k128 * (4 * M8_TILE), tx_b, b_ready + 8 * st, pol_keep);
      }
    }
  } else if (warp == W_SFA) {
    const int rt_128 = (BM_ACT == 32) ? (rt_act >> 2) : (rt_act >> 1);
    const int sub_idx = (BM_ACT == 32) ? (rt_act & 3) : (rt_act & 1);
    const bool ok0 = (m0 + lane) < M;
    const bool ok1 = (BM_ACT == 64) && ((m0 + 32 + lane) < M);
    for (int k128 = 0; k128 < F8_NK128; ++k128) {
      const int st = k128 % FM_STAGES;
      const uint32_t ph = (uint32_t)((k128 / FM_STAGES) & 1);
      const long long sf_blk = ((long long)rt_128 * F8_NK128 + k128) * M8_SF_BYTES + lane * 16;
      uint32_t sf4_0 = 0x7f7f7f7fu;
      uint32_t sf4_1 = 0x7f7f7f7fu;
      if constexpr (BM_ACT == 32) {
        if (ok0) sf4_0 = __ldg(reinterpret_cast<const uint32_t*>(H_SF + sf_blk + sub_idx * 4));
      } else {
        const uint2 sf2 = __ldg(reinterpret_cast<const uint2*>(H_SF + sf_blk + sub_idx * 8));
        if (ok0) sf4_0 = sf2.x;
        if (ok1) sf4_1 = sf2.y;
      }
      // Wait for TMA on H_MX8 (which also guarantees W_MMA finished reading stage `st` SFA via empty barrier!).
      bar_wait(a_ready + 8 * st, ph);
      unsigned char* const stg_p = sm + st * FM_STG;
      *reinterpret_cast<uint16_t*>(stg_p + FM_SFA_E + lane * 16) = static_cast<uint16_t>(sf4_0 & 0xFFFFu);
      *reinterpret_cast<uint16_t*>(stg_p + FM_SFA_O + lane * 16) = static_cast<uint16_t>(sf4_0 >> 16);
      if constexpr (BM_ACT == 64) {
        *reinterpret_cast<uint16_t*>(stg_p + FM_SFA_E + lane * 16 + 4) = static_cast<uint16_t>(sf4_1 & 0xFFFFu);
        *reinterpret_cast<uint16_t*>(stg_p + FM_SFA_O + lane * 16 + 4) = static_cast<uint16_t>(sf4_1 >> 16);
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(sfa_ready + 8 * st);
    }
    // Non-blocking epilogue L2 discard on strictly L2-hot H_MX8 (all 64 k128 TMA reads already completed; overlaps W_MMA/epilogue!).
    if constexpr (DISCARD_L2) {
#pragma unroll 4
      for (int k128 = 0; k128 < F8_NK128; ++k128) {
        if (ok0) v17b_l2_discard_128(H_MX8 + (long long)(m0 + lane) * W + k128 * F8_KST);
        if constexpr (BM_ACT == 64) {
          if (ok1) v17b_l2_discard_128(H_MX8 + (long long)(m0 + 32 + lane) * W + k128 * F8_KST);
        }
      }
    }
  } else if (warp == W_MMA) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int k128 = 0; k128 < F8_NK128; ++k128) {
      const int st = k128 % FM_STAGES;
      const uint32_t ph = (uint32_t)((k128 / FM_STAGES) & 1);
      const uint32_t stg = base + st * FM_STG;
      const uint32_t b_e0 = stg + FM_B;
      const uint32_t b_e1 = b_e0 + M8_TILE;
      const uint32_t b_o0 = b_e1 + M8_TILE;
      const uint32_t b_o1 = b_o0 + M8_TILE;
      const uint32_t tsfa_e = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfa_o = tm + 288 + (uint32_t)(st * 4);
      const uint32_t tsfb_e0 = tm + 304 + (uint32_t)(st * 4);
      const uint32_t tsfb_e1 = tm + 320 + (uint32_t)(st * 4);
      const uint32_t tsfb_ei = tm + 336 + (uint32_t)(st * 4);
      const uint32_t tsfb_o0 = tm + 352 + (uint32_t)(st * 4);
      const uint32_t tsfb_o1 = tm + 368 + (uint32_t)(st * 4);
      const uint32_t tsfb_oi = tm + 384 + (uint32_t)(st * 4);
      bar_wait(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb_e0, sdesc_sf(b_e0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_e1, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_ei, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      cp_sf_e(tsfb_o0, sdesc_sf(b_o0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_o1, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_oi, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait(sfa_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa_e, sdesc_sf(stg + FM_SFA_E));
      cp_sf_e(tsfa_o, sdesc_sf(stg + FM_SFA_O));
      const uint32_t acc0 = k128 > 0 ? 1u : 0u;
      const uint64_t ae0 = sdesc128_km(stg + FM_A + 0u);
      const uint64_t ae1 = sdesc128_km(stg + FM_A + 32u);
      mma_mxf8_e(tm, ae0, kdesc(b_e0, S2_TN0, 0), id128_0, tsfa_e, tsfb_e0, acc0);
      mma_mxf8_e(tm + S2_TN0, ae0, kdesc(b_e1, S2_TN0, 0), id128_0, tsfa_e, tsfb_e1, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ae0, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_e, tsfb_ei, acc0);
      mma_mxf8_e(tm, ae1, kdesc(b_e0, S2_TN0, 1), id128_1, tsfa_e, tsfb_e0, 1u);
      mma_mxf8_e(tm + S2_TN0, ae1, kdesc(b_e1, S2_TN0, 1), id128_1, tsfa_e, tsfb_e1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ae1, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_e, tsfb_ei, 1u);
      const uint64_t ao0 = sdesc128_km(stg + FM_A + 64u);
      const uint64_t ao1 = sdesc128_km(stg + FM_A + 96u);
      mma_mxf8_e(tm, ao0, kdesc(b_o0, S2_TN0, 0), id128_0, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao0, kdesc(b_o1, S2_TN0, 0), id128_0, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao0, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_o, tsfb_oi, 1u);
      mma_mxf8_e(tm, ao1, kdesc(b_o0, S2_TN0, 1), id128_1, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao1, kdesc(b_o1, S2_TN0, 1), id128_1, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao1, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_o, tsfb_oi, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else {
    const int r = tid, row = m0 + r;
    const int rt_128 = (BM_ACT == 32) ? (rt_act >> 2) : (rt_act >> 1);
    const int r_128 = (BM_ACT == 32) ? (((rt_act & 3) << 5) + r) : (((rt_act & 1) << 6) + r);
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == W_MMA) {
    __syncwarp();
    tm_dealloc(tm, 512);
  }
#else
  (void)H_MX8; (void)H_SF; (void)WT; (void)ACT; (void)INJ; (void)M; (void)N; (void)tmh_mx8;
#endif
}

// V16.2: 1-CTA-per-32-row K128 Full-Width (256+16 cols) MXFP8 down_d8 (0 bit diffs vs down_mx8_64_s4_rinv, 0 B spills!).
// Launches Grid=(tiles128 * 4, 1, 1): 20 CTAs @ S=640 (1.000 exact 1/SM wave, 0 cluster sync), 1.0x normalizer compute
// (4x less work than 64s4!), 1.0x H L2 TMA reads (2x less than 64s4!), 16 active 0-bank-conflict normalizer warps/SM,
// 64 K128 stages (half the barriers/fences), single contiguous 40,960 B WT bulk_g2s, and full N=128 tcgen05 MMA!
template <bool USE_I8 = false>
__device__ __forceinline__ void down_mx8_32_1c_impl(const __nv_bfloat16* __restrict__ H,
                                                    const float4* __restrict__ RINV_IN,
                                                    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                    uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M,
                                                    int N, const CUtensorMap* tmh32,
                                                    const __nv_bfloat16* __restrict__ H_ISC = nullptr) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_32 = blockIdx.x, m0 = rt_32 * BM32;
  if (m0 >= M) {
    // Trailing 32-row quarter-tile (m0 >= M): cleanly zero all 256 ACT cols (1,024 uint4s) without touching TMEM/TMA/INJ!
    const int rt_128 = rt_32 >> 2;
    const int r_off = (rt_32 & 3) << 5;
    for (int idx = tid; idx < UKB * 8 * BM32; idx += F32_THREADS) {
      const int kb_up = idx >> 8;
      const int kg = (idx >> 5) & 7;
      const int r_128 = r_off + (idx & 31);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + F32_BAR;
  const uint32_t b_ready = raw_ready + 8 * F32_STAGES;
  const uint32_t aready = b_ready + 8 * F32_STAGES;
  const uint32_t empty = aready + 8 * F32_STAGES;
  const uint32_t accf = empty + 8 * F32_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + F32_BAR + (4 * F32_STAGES + 1) * 8);
  if (tid == 0) {
    for (int i = 0; i < F32_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 16);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows 32..127 of both F32_A_E and F32_A_O (2,304 uint4s across 3 stages) and pre-fill SFA_E/SFA_O with 127u ONCE.
  for (int idx = tid; idx < F32_STAGES * 2 * 4 * 96; idx += F32_THREADS) {
    const int st = idx / (2 * 4 * 96);
    const int rem0 = idx - st * (2 * 4 * 96);
    const int half = rem0 / (4 * 96);
    const int rem1 = rem0 - half * (4 * 96);
    const int kg = rem1 / 96;
    const int rr = 32 + (rem1 - kg * 96);
    const int a_base = (half == 0) ? F32_A_E : F32_A_O;
    *reinterpret_cast<uint4*>(sm + st * F32_STG + a_base + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < F32_STAGES * 64) {
    const int st = tid >> 6;
    const int half = (tid >> 5) & 1;
    const int rr = tid & 31;
    const int sfa_base = (half == 0) ? F32_SFA_E : F32_SFA_O;
    *reinterpret_cast<uint4*>(sm + st * F32_STG + sfa_base + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 18) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;

  if (warp == 17) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      constexpr uint32_t tx_raw = (USE_I8 ? (BM32 * 128) : (2 * BM32 * BK * 2)) + F32_SC_BLK;
      constexpr uint32_t tx_b = 4 * M8_TILE;
      for (int k128 = 0; k128 < F32_NK128; ++k128) {
        const int st = k128 % F32_STAGES;
        bar_wait(empty + 8 * st, (uint32_t)(((k128 / F32_STAGES) & 1) ^ 1));
        const uint32_t stg = base + st * F32_STG;
        const uint32_t rb = raw_ready + 8 * st;
        // Issue RAW + SCALE first so all 16 normalizer warps start immediately while 40 KiB WT streams overlapped!
        bar_expect(rb, tx_raw);
        if constexpr (USE_I8) {
          tma2d_hint(stg + F32_RAW_E, tmh32, k128 * 128, m0, rb, pol_keep);
        } else {
          tma2d_hint(stg + F32_RAW_E, tmh32, (2 * k128) * BK, m0, rb, pol_keep);
          tma2d_hint(stg + F32_RAW_O, tmh32, (2 * k128 + 1) * BK, m0, rb, pol_keep);
        }
        bulk_g2s(base + F32_SC + st * F32_SC_BLK, SCALE + k128 * F32_KST, F32_SC_BLK, rb);
        bar_expect(b_ready + 8 * st, tx_b);
        bulk_g2s_hint(stg + F32_B, WT + (long long)k128 * (4 * M8_TILE), tx_b, b_ready + 8 * st, pol_keep);
      }
    }
  } else if (warp == 18) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int k128 = 0; k128 < F32_NK128; ++k128) {
      const int st = k128 % F32_STAGES;
      const uint32_t ph = (uint32_t)((k128 / F32_STAGES) & 1);
      const uint32_t stg = base + st * F32_STG;
      const uint32_t b_e0 = stg + F32_B;
      const uint32_t b_e1 = b_e0 + M8_TILE;
      const uint32_t b_o0 = b_e1 + M8_TILE;
      const uint32_t b_o1 = b_o0 + M8_TILE;
      const uint32_t tsfa_e = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfa_o = tm + 288 + (uint32_t)(st * 4);
      const uint32_t tsfb_e0 = tm + 304 + (uint32_t)(st * 4);
      const uint32_t tsfb_e1 = tm + 320 + (uint32_t)(st * 4);
      const uint32_t tsfb_ei = tm + 336 + (uint32_t)(st * 4);
      const uint32_t tsfb_o0 = tm + 352 + (uint32_t)(st * 4);
      const uint32_t tsfb_o1 = tm + 368 + (uint32_t)(st * 4);
      const uint32_t tsfb_oi = tm + 384 + (uint32_t)(st * 4);
      bar_wait(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb_e0, sdesc_sf(b_e0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_e1, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_ei, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      cp_sf_e(tsfb_o0, sdesc_sf(b_o0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_o1, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_oi, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa_e, sdesc_sf(stg + F32_SFA_E));
      cp_sf_e(tsfa_o, sdesc_sf(stg + F32_SFA_O));
      const uint32_t acc0 = k128 > 0 ? 1u : 0u;
      const uint64_t ae0 = kdesc(stg + F32_A_E, BM, 0);
      const uint64_t ae1 = kdesc(stg + F32_A_E, BM, 1);
      mma_mxf8_e(tm, ae0, kdesc(b_e0, S2_TN0, 0), id128_0, tsfa_e, tsfb_e0, acc0);
      mma_mxf8_e(tm + S2_TN0, ae0, kdesc(b_e1, S2_TN0, 0), id128_0, tsfa_e, tsfb_e1, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ae0, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_e, tsfb_ei, acc0);
      mma_mxf8_e(tm, ae1, kdesc(b_e0, S2_TN0, 1), id128_1, tsfa_e, tsfb_e0, 1u);
      mma_mxf8_e(tm + S2_TN0, ae1, kdesc(b_e1, S2_TN0, 1), id128_1, tsfa_e, tsfb_e1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ae1, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_e, tsfb_ei, 1u);
      const uint64_t ao0 = kdesc(stg + F32_A_O, BM, 0);
      const uint64_t ao1 = kdesc(stg + F32_A_O, BM, 1);
      mma_mxf8_e(tm, ao0, kdesc(b_o0, S2_TN0, 0), id128_0, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao0, kdesc(b_o1, S2_TN0, 0), id128_0, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao0, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_o, tsfb_oi, 1u);
      mma_mxf8_e(tm, ao1, kdesc(b_o0, S2_TN0, 1), id128_1, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao1, kdesc(b_o1, S2_TN0, 1), id128_1, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao1, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_o, tsfb_oi, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 1) {
    // 16 normalizer warps (warps 1..16, 512 threads = 4 warps/SMSP): ZERO-bank-conflict mapping over 32 x 128!
    // k32 = nwarp & 3 (warp-uniform 32-elem MXFP8 block), row_grp = nwarp >> 2 (8 rows/warp),
    // sub = nlane >> 3 (4 x 8-elem chunks per 32-elem block -> 2 shfl_xor ops: xor 8, xor 16), 8 live floats/lane!
    const int p = tid - 32;
    const int nwarp = p >> 5, nlane = p & 31;
    const int k32 = nwarp & 3, is_odd = k32 >> 1, kh = k32 & 1;
    const int row_grp = nwarp >> 2, sub = nlane >> 3;
    const int r = (row_grp << 3) | (nlane & 7), row = m0 + r;
    const bool ok = row < M;
    const int raw_off = (is_odd ? F32_RAW_O : F32_RAW_E) + r * 128 + (((kh * 4 + sub) ^ (r & 7)) << 4);
    const int a_off = (is_odd ? F32_A_O : F32_A_E) + (int)off_fp8(BM, r, kh * 32 + sub * 8);
    const int sfa_off = (is_odd ? F32_SFA_O : F32_SFA_E) + r * 16 + kh;  // r < 32
    const unsigned char* const sc_base = sm + F32_SC + (k32 * 32 + sub * 8) * 4;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    int k128 = 0;
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < F32_PERS128; ++kp, ++k128) {
        const int st = k128 % F32_STAGES;
        bar_wait(raw_ready + 8 * st, (uint32_t)((k128 / F32_STAGES) & 1));
        unsigned char* const stg_p = sm + st * F32_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sc_base + st * F32_SC_BLK);
        const float4 s0 = sc[0], s1 = sc[1];
        float f0, f1, f2, f3, f4, f5, f6, f7;
        if constexpr (USE_I8) {
          const int raw_off_i8 = F32_RAW_E + r * 128 + k32 * 32 + sub * 8;
          const uint2 q8 = ok ? *reinterpret_cast<const uint2*>(stg_p + raw_off_i8) : make_uint2(0u, 0u);
          const float sc_h = ok ? __bfloat162float(__ldg(H_ISC + (long long)row * 256 + k128 * 4 + k32)) : 0.0f;
          f0 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q8.x & 0xFFu)), sc_h)), rv, s0.x);
          f1 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.x >> 8) & 0xFFu)), sc_h)), rv, s0.y);
          f2 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.x >> 16) & 0xFFu)), sc_h)), rv, s0.z);
          f3 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.x >> 24) & 0xFFu)), sc_h)), rv, s0.w);
          f4 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q8.y & 0xFFu)), sc_h)), rv, s1.x);
          f5 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.y >> 8) & 0xFFu)), sc_h)), rv, s1.y);
          f6 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.y >> 16) & 0xFFu)), sc_h)), rv, s1.z);
          f7 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q8.y >> 24) & 0xFFu)), sc_h)), rv, s1.w);
        } else {
          const uint4 v = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off) : make_uint4(0u, 0u, 0u, 0u);
          f0 = nrm(lo(v.x), rv, s0.x); f1 = nrm(hi(v.x), rv, s0.y);
          f2 = nrm(lo(v.y), rv, s0.z); f3 = nrm(hi(v.y), rv, s0.w);
          f4 = nrm(lo(v.z), rv, s1.x); f5 = nrm(hi(v.z), rv, s1.y);
          f6 = nrm(lo(v.w), rv, s1.z); f7 = nrm(hi(v.w), rv, s1.w);
        }
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        float amax = fmaxf(m0_, m1_);
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint2*>(stg_p + a_off) =
            make_uint2(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
  } else {
    // Epilogue warp 0: TMEM lanes 0..31 (rows 0..31), all 256 ACT cols (8 x ld32) + INJ (1 x ld16), 0 bit diffs!
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_32 >> 2;
    const int r_128 = ((rt_32 & 3) << 5) + r;
    const uint32_t tl = tm;
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 18) {
    __syncwarp();
    tm_dealloc(tm, 512);
  }
#else
  (void)H; (void)RINV_IN; (void)SCALE; (void)WT; (void)ACT; (void)INJ; (void)M; (void)N; (void)tmh32;
#endif
}

// V16.3 L3a: 1-CTA-per-64-row K128 Full-Width (256+16 cols) MXFP8 down_d8 (0 bit diffs vs down_mx8_32_1c_rinv, 0 B spills!).
// Launches Grid=(tiles128 * 2, 1, 1): 20 CTAs @ S_attn=1280 (1.000 exact 1/SM wave, 0 cluster sync), 2x tcgen05 MMA M-row
// efficiency (64/128 vs 32/128), 2x fewer WT L2 reads per token, 16 active 0-bank-conflict normalizer warps/SM (1x xor-16
// shuffle, 128-bit uint4 A stores), 64 K128 stages, single contiguous 40,960 B WT bulk_g2s, and 220.6 KiB SMEM (<= 226 KiB)!
template <bool USE_I8 = false>
__device__ __forceinline__ void down_mx8_64_1c_impl(const __nv_bfloat16* __restrict__ H,
                                                    const float4* __restrict__ RINV_IN,
                                                    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                    uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M,
                                                    int N, const CUtensorMap* tmh64,
                                                    const __nv_bfloat16* __restrict__ H_ISC = nullptr) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = blockIdx.x, m0 = rt_64 * BM64;
  if (m0 >= M) {
    // Trailing odd 64-row half-tile (m0 >= M): cleanly zero all 256 ACT cols (2,048 uint4s) without touching TMEM/TMA/INJ!
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < UKB * 8 * BM64; idx += F64_THREADS) {
      const int kb_up = idx >> 9;
      const int kg = (idx >> 6) & 7;
      const int r_128 = r_off + (idx & 63);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + F64_BAR;
  const uint32_t b_ready = raw_ready + 8 * F64_STAGES;
  const uint32_t aready = b_ready + 8 * F64_STAGES;
  const uint32_t empty = aready + 8 * F64_STAGES;
  const uint32_t accf = empty + 8 * F64_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + F64_BAR + (4 * F64_STAGES + 1) * 8);
  if (tid == 0) {
    for (int i = 0; i < F64_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 16);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows 64..127 of both F64_A_E and F64_A_O (1,536 uint4s across 3 stages) and pre-fill SFA_E/SFA_O with 127u ONCE.
  for (int idx = tid; idx < F64_STAGES * 2 * 4 * 64; idx += F64_THREADS) {
    const int st = idx >> 9;
    const int half = (idx >> 8) & 1;
    const int kg = (idx >> 6) & 3;
    const int rr = 64 + (idx & 63);
    const int a_base = (half == 0) ? F64_A_E : F64_A_O;
    *reinterpret_cast<uint4*>(sm + st * F64_STG + a_base + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < F64_STAGES * 64) {
    const int st = tid >> 6;
    const int half = (tid >> 5) & 1;
    const int rr = tid & 31;
    const int sfa_base = (half == 0) ? F64_SFA_E : F64_SFA_O;
    *reinterpret_cast<uint4*>(sm + st * F64_STG + sfa_base + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 19) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;

  if (warp == 18) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      constexpr uint32_t tx_raw = (USE_I8 ? (BM64 * 128) : (2 * BM64 * BK * 2)) + F64_SC_BLK;
      constexpr uint32_t tx_b = 4 * M8_TILE;
      for (int k128 = 0; k128 < F64_NK128; ++k128) {
        const int st = k128 % F64_STAGES;
        bar_wait(empty + 8 * st, (uint32_t)(((k128 / F64_STAGES) & 1) ^ 1));
        const uint32_t stg = base + st * F64_STG;
        const uint32_t rb = raw_ready + 8 * st;
        // Issue RAW + SCALE first so all 16 normalizer warps start immediately while 40 KiB WT streams overlapped!
        bar_expect(rb, tx_raw);
        if constexpr (USE_I8) {
          tma2d_hint(stg + F64_RAW_E, tmh64, k128 * 128, m0, rb, pol_keep);
        } else {
          tma2d_hint(stg + F64_RAW_E, tmh64, (2 * k128) * BK, m0, rb, pol_keep);
          tma2d_hint(stg + F64_RAW_O, tmh64, (2 * k128 + 1) * BK, m0, rb, pol_keep);
        }
        bulk_g2s(base + F64_SC + st * F64_SC_BLK, SCALE + k128 * F64_KST, F64_SC_BLK, rb);
        bar_expect(b_ready + 8 * st, tx_b);
        bulk_g2s_hint(stg + F64_B, WT + (long long)k128 * (4 * M8_TILE), tx_b, b_ready + 8 * st, pol_keep);
      }
    }
  } else if (warp == 19) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int k128 = 0; k128 < F64_NK128; ++k128) {
      const int st = k128 % F64_STAGES;
      const uint32_t ph = (uint32_t)((k128 / F64_STAGES) & 1);
      const uint32_t stg = base + st * F64_STG;
      const uint32_t b_e0 = stg + F64_B;
      const uint32_t b_e1 = b_e0 + M8_TILE;
      const uint32_t b_o0 = b_e1 + M8_TILE;
      const uint32_t b_o1 = b_o0 + M8_TILE;
      const uint32_t tsfa_e = tm + 272 + (uint32_t)(st * 4);
      const uint32_t tsfa_o = tm + 288 + (uint32_t)(st * 4);
      const uint32_t tsfb_e0 = tm + 304 + (uint32_t)(st * 4);
      const uint32_t tsfb_e1 = tm + 320 + (uint32_t)(st * 4);
      const uint32_t tsfb_ei = tm + 336 + (uint32_t)(st * 4);
      const uint32_t tsfb_o0 = tm + 352 + (uint32_t)(st * 4);
      const uint32_t tsfb_o1 = tm + 368 + (uint32_t)(st * 4);
      const uint32_t tsfb_oi = tm + 384 + (uint32_t)(st * 4);
      bar_wait(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb_e0, sdesc_sf(b_e0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_e1, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_ei, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      cp_sf_e(tsfb_o0, sdesc_sf(b_o0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_o1, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_oi, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa_e, sdesc_sf(stg + F64_SFA_E));
      cp_sf_e(tsfa_o, sdesc_sf(stg + F64_SFA_O));
      const uint32_t acc0 = k128 > 0 ? 1u : 0u;
      const uint64_t ae0 = kdesc(stg + F64_A_E, BM, 0);
      const uint64_t ae1 = kdesc(stg + F64_A_E, BM, 1);
      mma_mxf8_e(tm, ae0, kdesc(b_e0, S2_TN0, 0), id128_0, tsfa_e, tsfb_e0, acc0);
      mma_mxf8_e(tm + S2_TN0, ae0, kdesc(b_e1, S2_TN0, 0), id128_0, tsfa_e, tsfb_e1, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ae0, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_e, tsfb_ei, acc0);
      mma_mxf8_e(tm, ae1, kdesc(b_e0, S2_TN0, 1), id128_1, tsfa_e, tsfb_e0, 1u);
      mma_mxf8_e(tm + S2_TN0, ae1, kdesc(b_e1, S2_TN0, 1), id128_1, tsfa_e, tsfb_e1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ae1, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_e, tsfb_ei, 1u);
      const uint64_t ao0 = kdesc(stg + F64_A_O, BM, 0);
      const uint64_t ao1 = kdesc(stg + F64_A_O, BM, 1);
      mma_mxf8_e(tm, ao0, kdesc(b_o0, S2_TN0, 0), id128_0, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao0, kdesc(b_o1, S2_TN0, 0), id128_0, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao0, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_o, tsfb_oi, 1u);
      mma_mxf8_e(tm, ao1, kdesc(b_o0, S2_TN0, 1), id128_1, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao1, kdesc(b_o1, S2_TN0, 1), id128_1, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao1, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_o, tsfb_oi, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 2) {
    // 16 normalizer warps (warps 2..17, 512 threads = 4 warps/SMSP): ZERO-bank-conflict mapping over 64 x 128!
    // k32 = nwarp & 3 (warp-uniform 32-elem MXFP8 block), row_grp = nwarp >> 2 (16 rows/warp),
    // sub = nlane >> 4 (2 x 16-elem halves per 32-elem block -> 1 shfl_xor op: xor 16), 128-bit uint4 A stores!
    const int p = tid - 64;
    const int nwarp = p >> 5, nlane = p & 31;
    const int k32 = nwarp & 3, is_odd = k32 >> 1, kh = k32 & 1;
    const int row_grp = nwarp >> 2, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = (row_grp << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int raw_base = is_odd ? F64_RAW_O : F64_RAW_E;
    const int raw_off0 = raw_base + r * 128 + (((q16 * 2 + 0) ^ (r & 7)) << 4);
    const int raw_off1 = raw_base + r * 128 + (((q16 * 2 + 1) ^ (r & 7)) << 4);
    const int a_off = (is_odd ? F64_A_O : F64_A_E) + (int)off_fp8(BM, r, q16 * 16);
    const int sfa_off = (is_odd ? F64_SFA_O : F64_SFA_E) + (r & 31) * 16 + (r >> 5) * 4 + kh;
    const unsigned char* const sc_base = sm + F64_SC + (k32 * 32 + sub * 16) * 4;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    int k128 = 0;
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < F64_PERS128; ++kp, ++k128) {
        const int st = k128 % F64_STAGES;
        bar_wait(raw_ready + 8 * st, (uint32_t)((k128 / F64_STAGES) & 1));
        unsigned char* const stg_p = sm + st * F64_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sc_base + st * F64_SC_BLK);
        const float4 s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        float f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14, f15;
        if constexpr (USE_I8) {
          const int raw_off_i8 = F64_RAW_E + r * 128 + k32 * 32 + sub * 16;
          const uint4 q16 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off_i8) : make_uint4(0u, 0u, 0u, 0u);
          const float sc_h = ok ? __bfloat162float(__ldg(H_ISC + (long long)row * 256 + k128 * 4 + k32)) : 0.0f;
          f0  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q16.x & 0xFFu)), sc_h)), rv, s0.x);
          f1  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.x >> 8) & 0xFFu)), sc_h)), rv, s0.y);
          f2  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.x >> 16) & 0xFFu)), sc_h)), rv, s0.z);
          f3  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.x >> 24) & 0xFFu)), sc_h)), rv, s0.w);
          f4  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q16.y & 0xFFu)), sc_h)), rv, s1.x);
          f5  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.y >> 8) & 0xFFu)), sc_h)), rv, s1.y);
          f6  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.y >> 16) & 0xFFu)), sc_h)), rv, s1.z);
          f7  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.y >> 24) & 0xFFu)), sc_h)), rv, s1.w);
          f8  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q16.z & 0xFFu)), sc_h)), rv, s2.x);
          f9  = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.z >> 8) & 0xFFu)), sc_h)), rv, s2.y);
          f10 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.z >> 16) & 0xFFu)), sc_h)), rv, s2.z);
          f11 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.z >> 24) & 0xFFu)), sc_h)), rv, s2.w);
          f12 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(q16.w & 0xFFu)), sc_h)), rv, s3.x);
          f13 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.w >> 8) & 0xFFu)), sc_h)), rv, s3.y);
          f14 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.w >> 16) & 0xFFu)), sc_h)), rv, s3.z);
          f15 = nrm(rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((q16.w >> 24) & 0xFFu)), sc_h)), rv, s3.w);
        } else {
          const uint4 v0 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off0) : make_uint4(0u, 0u, 0u, 0u);
          const uint4 v1 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off1) : make_uint4(0u, 0u, 0u, 0u);
          f0 = nrm(lo(v0.x), rv, s0.x); f1 = nrm(hi(v0.x), rv, s0.y);
          f2 = nrm(lo(v0.y), rv, s0.z); f3 = nrm(hi(v0.y), rv, s0.w);
          f4 = nrm(lo(v0.z), rv, s1.x); f5 = nrm(hi(v0.z), rv, s1.y);
          f6 = nrm(lo(v0.w), rv, s1.z); f7 = nrm(hi(v0.w), rv, s1.w);
          f8 = nrm(lo(v1.x), rv, s2.x); f9 = nrm(hi(v1.x), rv, s2.y);
          f10 = nrm(lo(v1.y), rv, s2.z); f11 = nrm(hi(v1.y), rv, s2.w);
          f12 = nrm(lo(v1.z), rv, s3.x); f13 = nrm(hi(v1.z), rv, s3.y);
          f14 = nrm(lo(v1.w), rv, s3.z); f15 = nrm(hi(v1.w), rv, s3.w);
        }
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        const float m2_ = fmaxf(fmaxf(fabsf(f8), fabsf(f9)), fmaxf(fabsf(f10), fabsf(f11)));
        const float m3_ = fmaxf(fmaxf(fabsf(f12), fabsf(f13)), fmaxf(fabsf(f14), fabsf(f15)));
        float amax = fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint4*>(stg_p + a_off) =
            make_uint4(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s),
                       f4_to_e4m3x4_hc(f8 * inv_s, f9 * inv_s, f10 * inv_s, f11 * inv_s),
                       f4_to_e4m3x4_hc(f12 * inv_s, f13 * inv_s, f14 * inv_s, f15 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
  } else {
    // Epilogue warps 0..1: TMEM lanes 0..63 (rows 0..63), all 256 ACT cols (8 x ld32) + INJ (1 x ld16), 0 bit diffs!
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 19) {
    __syncwarp();
    tm_dealloc(tm, 512);
  }
#else
  (void)H; (void)RINV_IN; (void)SCALE; (void)WT; (void)ACT; (void)INJ; (void)M; (void)N; (void)tmh64;
#endif
}

// 2-CTA N-split per 32-row MXFP8 down_d8 (__cluster_dims__(2, 1, 1), BM32=32 rows, N=128 cols/CTA, 2 CTAs/SM, 256 TMEM cols).
// Launches Grid=(tiles128 * 8, 1, 1): cluster pair (ct=0, ct=1) multicasts H + SCALE once (2x->1x L2 reads), 0 bit diffs!
__device__ __forceinline__ void down_mx8_32_s2_impl(const __nv_bfloat16* __restrict__ H,
                                                    const float4* __restrict__ RINV_IN,
                                                    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                                    uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M,
                                                    int N, const CUtensorMap* tmh32) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_32 = blockIdx.x >> 1, ct = blockIdx.x & 1, m0 = rt_32 * BM32;
  if (m0 >= M) {
    // Trailing quarter-tile (cluster-uniform m0 >= M): zero this ct's 128 ACT columns for these 32 rows cleanly!
    const int rt_128 = rt_32 >> 2;
    const int r_off = (rt_32 & 3) << 5;
    for (int idx = tid; idx < 2 * 8 * BM32; idx += M32_THREADS) {
      const int kb_up = ct * 2 + (idx >> 8);
      const int kg = (idx >> 5) & 7;
      const int r_128 = r_off + (idx & 31);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }
  const uint32_t cta = cluster_rank();
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + M32S2_BAR;
  const uint32_t b_ready = raw_ready + 8 * M32S2_STAGES;
  const uint32_t aready = b_ready + 8 * M32S2_STAGES;
  const uint32_t empty = aready + 8 * M32S2_STAGES;
  const uint32_t accf = empty + 8 * M32S2_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + M32S2_BAR + 17 * 8);
  if (tid == 0) {
    const uint32_t empty_cnt = (cta == 0u) ? 2u : 1u;
    for (int i = 0; i < M32S2_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 4);
      bar_init(empty + 8 * i, empty_cnt);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero rows 32..127 of M32S2_A (1,536 uint4s) and pre-fill ALL 512 B of M32S2_SFA with neutral 127u ONCE.
  for (int idx = tid; idx < M32S2_STAGES * 4 * 96; idx += M32_THREADS) {
    const int st = idx / (4 * 96);
    const int rem = idx - st * (4 * 96);
    const int kg = rem / 96;
    const int rr = 32 + (rem - kg * 96);
    *reinterpret_cast<uint4*>(sm + st * M32S2_STG + M32S2_A + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < M32S2_STAGES * 32) {
    const int st = tid >> 5, rr = tid & 31;
    *reinterpret_cast<uint4*>(sm + st * M32S2_STG + M32S2_SFA + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 6) tm_alloc(su32(slot), 256);
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = (ct == 1) && (N > LOW);
  if (warp == 5) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      if (cta == 0u) {
        constexpr uint32_t tx_raw = BM32 * BK * 2 + SC_BLK;
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M32S2_STAGES;
          bar_wait(empty + 8 * st, ((kb / M32S2_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M32S2_STG;
          const uint32_t rb = raw_ready + 8 * st;
          bar_expect_cluster(mapa_u32(rb, 0u), tx_raw);
          bar_expect_cluster(mapa_u32(rb, 1u), tx_raw);
          tma2d_mcast(stg + M32S2_RAW, tmh32, kb * BK, m0, rb, 0x3u, pol_keep);
          bulk_mcast(base + M32S2_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, rb, 0x3u, pol_keep);
          bar_expect(b_ready + 8 * st, M8_TILE);
          bulk_g2s_hint(stg + M32S2_B, WT + (long long)(kb * 2 + ct) * M8_TILE, M8_TILE, b_ready + 8 * st, pol_keep);
        }
      } else {
        for (int kb = 0; kb < NKB; ++kb) {
          const int st = kb % M32S2_STAGES;
          bar_wait(empty + 8 * st, ((kb / M32S2_STAGES) & 1) ^ 1);
          const uint32_t stg = base + st * M32S2_STG;
          bar_expect(b_ready + 8 * st, M8_TILE);
          bulk_g2s_hint(stg + M32S2_B, WT + (long long)(kb * 2 + ct) * M8_TILE, M8_TILE, b_ready + 8 * st, pol_keep);
        }
      }
    }
  } else if (warp == 6) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % M32S2_STAGES;
      const uint32_t ph = (uint32_t)((kb / M32S2_STAGES) & 1);
      const uint32_t stg = base + st * M32S2_STG;
      const uint32_t b_a = stg + M32S2_B;
      const uint32_t tsfa = tm + 144 + (uint32_t)(st * 4);
      const uint32_t tsfb0 = tm + 160 + (uint32_t)(st * 4);
      const uint32_t tsfb1 = tm + 176 + (uint32_t)(st * 4);
      bar_wait(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb0, sdesc_sf(b_a + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb1, sdesc_sf(b_a + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa, sdesc_sf(stg + M32S2_SFA));
      const uint64_t ad0 = kdesc(stg + M32S2_A, BM, 0);
      const uint64_t ad1 = kdesc(stg + M32S2_A, BM, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, ad0, kdesc(b_a, S2_TN0, 0), id128_0, tsfa, tsfb0, acc0);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad0, kdesc(b_a + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa, tsfb1, acc0);
      mma_mxf8_e(tm, ad1, kdesc(b_a, S2_TN0, 1), id128_1, tsfa, tsfb0, 1u);
      if (do_inj) mma_mxf8_e(tm + S2_TN0, ad1, kdesc(b_a + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa, tsfb1, 1u);
      commit_e(empty + 8 * st);
      if (cta == 1u) commit_e(mapa_u32(empty + 8 * st, 0u));
    }
    commit_e(accf);
  } else if (warp >= 1) {
    // 4 normalizer warps (warps 1..4, 128 threads): ZERO-bank-conflict lane mapping over rows 0..31!
    const int p = tid - 32;
    const int nwarp = p >> 5, nlane = p & 31;
    const int kh = nwarp & 1, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = ((nwarp >> 1) << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int raw_off0 = M32S2_RAW + r * 128 + (((q16 * 2 + 0) ^ (r & 7)) << 4);
    const int raw_off1 = M32S2_RAW + r * 128 + (((q16 * 2 + 1) ^ (r & 7)) << 4);
    const int a_off = M32S2_A + (int)off_fp8(BM, r, q16 * 16);
    const int sfa_off = M32S2_SFA + r * 16 + kh;  // r < 32
    const unsigned char* const sc_base = sm + M32S2_SC + q16 * 64;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < PERS; ++kp) {
        const int kb = sx * PERS + kp;
        const int st = kb & 3;
        bar_wait(raw_ready + 8 * st, (uint32_t)((kb >> 2) & 1));
        unsigned char* const stg_p = sm + st * M32S2_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sc_base + st * SC_BLK);
        const uint4 v0 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 v1 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off1) : make_uint4(0u, 0u, 0u, 0u);
        const float4 s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        const float f0 = nrm(lo(v0.x), rv, s0.x), f1 = nrm(hi(v0.x), rv, s0.y);
        const float f2 = nrm(lo(v0.y), rv, s0.z), f3 = nrm(hi(v0.y), rv, s0.w);
        const float f4 = nrm(lo(v0.z), rv, s1.x), f5 = nrm(hi(v0.z), rv, s1.y);
        const float f6 = nrm(lo(v0.w), rv, s1.z), f7 = nrm(hi(v0.w), rv, s1.w);
        const float f8 = nrm(lo(v1.x), rv, s2.x), f9 = nrm(hi(v1.x), rv, s2.y);
        const float f10 = nrm(lo(v1.y), rv, s2.z), f11 = nrm(hi(v1.y), rv, s2.w);
        const float f12 = nrm(lo(v1.z), rv, s3.x), f13 = nrm(hi(v1.z), rv, s3.y);
        const float f14 = nrm(lo(v1.w), rv, s3.z), f15 = nrm(hi(v1.w), rv, s3.w);
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        const float m2_ = fmaxf(fmaxf(fabsf(f8), fabsf(f9)), fmaxf(fabsf(f10), fabsf(f11)));
        const float m3_ = fmaxf(fmaxf(fabsf(f12), fabsf(f13)), fmaxf(fabsf(f14), fabsf(f15)));
        float amax = fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint4*>(stg_p + a_off) =
            make_uint4(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s),
                       f4_to_e4m3x4_hc(f8 * inv_s, f9 * inv_s, f10 * inv_s, f11 * inv_s),
                       f4_to_e4m3x4_hc(f12 * inv_s, f13 * inv_s, f14 * inv_s, f15 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
  } else {
    // Epilogue warp 0: TMEM lanes 0..31 (rows 0..31), 128 cols -> 4 x ld32.
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_32 >> 2;
    const int r_128 = ((rt_32 & 3) << 5) + r;
    const uint32_t tl = tm;
    const uint64_t pol_keep = evict_last();
    bar_wait(accf, 0);
    tc_after();
    for (int c = 0; c < 4; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = ct * S2_TN0 + 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + S2_TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  tc_after();
  if (warp == 6) {
    __syncwarp();
    tm_dealloc(tm, 256);
  }
#endif
}

__device__ __forceinline__ void upmix_impl(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                           const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                           __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                                           const CUtensorMap* tmh) {
#if TF_TH_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x / NDT, jt = blockIdx.x % NDT, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + U_BAR, empty = full + 8 * U_STAGES, accf = empty + 8 * U_STAGES, hready = accf + 8;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + U_BAR + 7 * 8);
  if (tid == 0) {
    for (int i = 0; i < U_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(empty + 8 * i, 1);
      bar_init(hready + 8 * i, 1);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 9) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      for (int kb = 0; kb < UKB; ++kb) {
        const int st = kb % U_STAGES;
        bar_wait(empty + 8 * st, ((kb / U_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * U_STG;
        bar_expect(full + 8 * st, ACT_BLK + U_TILE);
        bulk_g2s_hint(stg + U_A, ACT + (long long)(rt * UKB + kb) * (ACT_BLK / 16), ACT_BLK, full + 8 * st, pol_keep);
        bulk_g2s_hint(stg + U_B, WT + (long long)(jt * UKB + kb) * (U_TILE / 16), U_TILE, full + 8 * st, pol_keep);
      }
      // UKB=4 (even): stage 0 last used at kb=2 (phase 1), stage 1 last used at kb=3 (phase 1).
      bar_wait(empty + 8 * 0, 1);
      bar_expect(hready + 0, 2 * U_HBOX);
      tma2d_evict(base + 0 * U_HBOX, tmh, 0 * D + jt * DB, m0, hready + 0);
      tma2d_evict(base + 1 * U_HBOX, tmh, 1 * D + jt * DB, m0, hready + 0);
      bar_wait(empty + 8 * 1, 1);
      bar_expect(hready + 8, 2 * U_HBOX);
      tma2d_evict(base + U_STG + 0 * U_HBOX, tmh, 2 * D + jt * DB, m0, hready + 8);
      tma2d_evict(base + U_STG + 1 * U_HBOX, tmh, 3 * D + jt * DB, m0, hready + 8);
    }
  } else if (warp == 9) {
    const uint32_t idesc = idesc_bf16(DB);
    for (int kb = 0; kb < UKB; ++kb) {
      const int st = kb % U_STAGES;
      bar_wait(full + 8 * st, (kb / U_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * U_STG;
#pragma unroll
      for (int s = 0; s < S; ++s)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          mma_s(tm + s * DB, kdesc(stg + U_A, BM, k), kdesc(stg + U_B + s * (DB * BK * 2), DB, k), idesc,
                (kb > 0 || k > 0) ? 1u : 0u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else {
    const int q = warp & 3, g = warp >> 2, r = q * 32 + lane, row = m0 + r, d0 = jt * DB + 32 * g;
    const bool ok = row < M;
    const float4 ri4 = ok ? __ldg(RINV + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    const uint32_t tl = tm + ((uint32_t)(q * 32) << 16) + 32 * g;
    unsigned char* const mx_row = sm + U_MX + r * 128;
    bar_wait(accf, 0);
    tc_after();
    float xs = 0.0f;
    for (int half = 0; half < 2; ++half) {
      const int d = d0 + 16 * half;
      const int c0 = 2 * (2 * g + half), c1 = c0 + 1;
      const int sw0 = (c0 ^ (r & 7)) << 4, sw1 = (c1 ^ (r & 7)) << 4;
      float tot[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) tot[i] = 0.0f;
#pragma unroll
      for (int s = 0; s < S; ++s) {
        if (half == 0 && s == 0) bar_wait(hready + 0, 0);
        if (half == 0 && s == 2) bar_wait(hready + 8, 0);
        uint32_t a[16];
        ld16(tl + s * DB + 16 * half, a);
        const unsigned char* h_row = sm + (s < 2 ? s * U_HBOX : U_STG + (s - 2) * U_HBOX) + r * 128;
        const uint4 hv[2] = {*reinterpret_cast<const uint4*>(h_row + sw0),
                             *reinterpret_cast<const uint4*>(h_row + sw1)};
        const uint32_t hw[8] = {hv[0].x, hv[0].y, hv[0].z, hv[0].w, hv[1].x, hv[1].y, hv[1].z, hv[1].w};
        const float4* sc = reinterpret_cast<const float4*>(SCALE + s * D + d);
        const float4 sc0 = __ldg(sc + 0), sc1 = __ldg(sc + 1), sc2 = __ldg(sc + 2), sc3 = __ldg(sc + 3);
        const float scf[16] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w,
                               sc2.x, sc2.y, sc2.z, sc2.w, sc3.x, sc3.y, sc3.z, sc3.w};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          const uint32_t nv2 = f2bf2(nrm(lo(hw[p]), ri[s], scf[2 * p]), nrm(hi(hw[p]), ri[s], scf[2 * p + 1]));
          const uint32_t a2 = f2bf2(__uint_as_float(a[2 * p]), __uint_as_float(a[2 * p + 1]));
          // Exhaustively verified on sm_110a: 0 diffs across all 65,533 BF16 inputs outside [-88.5, -87.5] (1e-38).
          const uint32_t sg2 = f2bf2(__fdividef(1.0f, __fadd_rn(1.0f, __expf(-lo(a2)))),
                                     __fdividef(1.0f, __fadd_rn(1.0f, __expf(-hi(a2)))));
          const uint32_t pr2 = mul_bf2(sg2, nv2);
          tot[2 * p] = __fadd_rn(tot[2 * p], lo(pr2));
          tot[2 * p + 1] = __fadd_rn(tot[2 * p + 1], hi(pr2));
        }
      }
      uint32_t mp[8];
#pragma unroll
      for (int p = 0; p < 8; ++p) {
        mp[p] = f2bf2(__fmul_rn(tot[2 * p], 0.25f), __fmul_rn(tot[2 * p + 1], 0.25f));
        xs = __fadd_rn(xs, lo(mp[p]));
        xs = __fadd_rn(xs, hi(mp[p]));
      }
      *reinterpret_cast<uint4*>(mx_row + sw0) = make_uint4(mp[0], mp[1], mp[2], mp[3]);
      *reinterpret_cast<uint4*>(mx_row + sw1) = make_uint4(mp[4], mp[5], mp[6], mp[7]);
    }
    if (ok) XSM[(long long)row * (D / 32) + d0 / 32] = xs;
    asm volatile("bar.sync 1, 256;\n" ::: "memory");
    const int cc = tid & 7, r0 = tid >> 3;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
      const int rr = r0 + step * 32;
      if (m0 + rr < M) {
        const uint4 v = *reinterpret_cast<const uint4*>(sm + U_MX + rr * 128 + ((cc ^ (rr & 7)) << 4));
        st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, v);
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 9) tm_dealloc(tm, 256);
#endif
}

// 4-subtile (256-dim) coalesced upmix_d8 (DB4=256 dims/CTA = 4 x DB=64, 2 CTAs/SM, 0 bit diffs vs upmix_d8!).
// Key M1 Iter-2 + v13 Track F3 features:
//   1. Coalesces XSM writes to exact 32.0/32.0 B/sector (st_l2_hint_v4 with evict_last -> 0 excessive global sectors!).
//   2. Caches SCALE[4][64] in SMEM via warp 8 bulk_g2s, prefetches H[0] during kb=0..3 MMAs, splits hready[0..3]!
//   3. v13 Track F3 QUANT_MODE=1 (RHT4-NVFP4) / QUANT_MODE=2 (MXFP8) fused epilogue:
//      - 8 consecutive lanes (cc=0..7) ALREADY own 64 contiguous BF16 elements of row rr in SMEM (0 extra SMEM/barriers!).
//      - Emits 32.0/32.0 B/sector coalesced OUT_Q + 16-byte uint4 512B SfAtom OUT_SF (0 bit diffs vs thor_lane.cu!).
//      - WRITE_BF16=false (attn_hc) drops 134.2 MB MIXED + 8.4 MB XSM writes completely; WRITE_BF16=true (mlp_hc) dual-emits!
template <int QUANT_MODE = 0, bool WRITE_BF16 = true, bool V18_OPT = false, int FAST_SIG = 0, bool BAR_TICKS = false>
__device__ __forceinline__ void upmix_256_impl(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                               const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                               __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                               uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs,
                                               int M, const CUtensorMap* tmh) {
#if TF_TH_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x / NDT4, jt4 = blockIdx.x % NDT4, m0 = rt * BM;
  const uint32_t base = su32(sm);
  const uint32_t full = base + U256_BAR;
  const uint32_t empty = full + 8 * U_STAGES;
  const uint32_t accf = empty + 8 * U_STAGES;
  const uint32_t hready = accf + 8;
  const uint32_t scready = hready + 32;
  const uint32_t subdone = scready + 8;
  const uint32_t mixdone = subdone + 8;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + U256_BAR + 12 * 8);
  if (tid == 0) {
    for (int i = 0; i < U_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    for (int s = 0; s < S; ++s) bar_init(hready + 8 * s, 1);
    bar_init(scready, 1);
    bar_init(subdone, 8);
    bar_init(mixdone, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 9) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      for (int sub = 0; sub < 4; ++sub) {
        const int jt = jt4 * 4 + sub;
        // Stage 0 [0..49KiB], U256_H0, and TMEM are free at mixdone — overlap sub's kb=0 + H[0] + kb=0 MMA with sub-1's epilogue stores!
        if (sub > 0) bar_wait_t<BAR_TICKS>(mixdone, (uint32_t)((sub - 1) & 1));
        bar_expect(full + 0, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 0 * U_STG + U_A, ACT + (long long)(rt * UKB + 0) * (ACT_BLK / 16), ACT_BLK, full + 0,
                      pol_keep);
        bulk_g2s_hint(base + 0 * U_STG + U_B, WT + (long long)(jt * UKB + 0) * (U_TILE / 16), U_TILE, full + 0,
                      pol_keep);
        bar_expect(hready + 0, U_HBOX);
        tma2d_evict(base + U256_H0, tmh, 0 * D + jt * DB, m0, hready + 0);
        // Wait for sub-1's epilogue stores to finish reading U256_MX (inside Stage 1) before overwriting Stage 1 with kb=1!
        if (sub > 0) bar_wait_t<BAR_TICKS>(subdone, (uint32_t)((sub - 1) & 1));
        bar_expect(full + 8, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 1 * U_STG + U_A, ACT + (long long)(rt * UKB + 1) * (ACT_BLK / 16), ACT_BLK, full + 8,
                      pol_keep);
        bulk_g2s_hint(base + 1 * U_STG + U_B, WT + (long long)(jt * UKB + 1) * (U_TILE / 16), U_TILE, full + 8,
                      pol_keep);
        bar_wait_t<BAR_TICKS>(empty + 0, 0);
        bar_expect(full + 0, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 0 * U_STG + U_A, ACT + (long long)(rt * UKB + 2) * (ACT_BLK / 16), ACT_BLK, full + 0,
                      pol_keep);
        bulk_g2s_hint(base + 0 * U_STG + U_B, WT + (long long)(jt * UKB + 2) * (U_TILE / 16), U_TILE, full + 0,
                      pol_keep);
        bar_wait_t<BAR_TICKS>(empty + 8, 0);
        bar_expect(full + 8, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 1 * U_STG + U_A, ACT + (long long)(rt * UKB + 3) * (ACT_BLK / 16), ACT_BLK, full + 8,
                      pol_keep);
        bulk_g2s_hint(base + 1 * U_STG + U_B, WT + (long long)(jt * UKB + 3) * (U_TILE / 16), U_TILE, full + 8,
                      pol_keep);
        bar_wait_t<BAR_TICKS>(empty + 0, 1);
        bar_expect(scready, S * DB * 4);
#pragma unroll
        for (int s = 0; s < S; ++s) {
          bulk_g2s_hint(base + U256_SC + s * (DB * 4), SCALE + s * D + jt * DB, DB * 4, scready, pol_keep);
        }
        bar_expect(hready + 8, U_HBOX);
        tma2d_evict(base + 0 * U_HBOX, tmh, 1 * D + jt * DB, m0, hready + 8);
        bar_expect(hready + 16, U_HBOX);
        tma2d_evict(base + 1 * U_HBOX, tmh, 2 * D + jt * DB, m0, hready + 16);
        bar_wait_t<BAR_TICKS>(empty + 8, 1);
        bar_expect(hready + 24, U_HBOX);
        tma2d_evict(base + U_STG, tmh, 3 * D + jt * DB, m0, hready + 24);
      }
    }
  } else if (warp == 9) {
    const uint32_t idesc = idesc_bf16(DB);
    for (int sub = 0; sub < 4; ++sub) {
      for (int kb = 0; kb < UKB; ++kb) {
        const int st = kb & 1;
        bar_wait_t<BAR_TICKS>(full + 8 * st, (uint32_t)(kb >> 1));
        tc_after();
        const uint32_t stg = base + st * U_STG;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
          for (int k = 0; k < 4; ++k)
            mma_s(tm + s * DB, kdesc(stg + U_A, BM, k), kdesc(stg + U_B + s * (DB * BK * 2), DB, k), idesc,
                  (kb > 0 || k > 0) ? 1u : 0u);
        commit_e(empty + 8 * st);
      }
      commit_e(accf);
    }
  } else {
    const int q = warp & 3, g = warp >> 2, r = q * 32 + lane, row = m0 + r;
    const bool ok = row < M;
    const float4 ri4 = ok ? __ldg(RINV + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    const uint32_t tl = tm + ((uint32_t)(q * 32) << 16) + 32 * g;
    unsigned char* const mx_row = sm + U256_MX + r * 128;
    float xs0 = 0.0f, xs1 = 0.0f, xs2 = 0.0f, xs3 = 0.0f;
    uint32_t sf_mx8[4] = {0u, 0u, 0u, 0u};
#pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
      const int jt = jt4 * 4 + sub;
      const uint32_t sub_ph = (uint32_t)(sub & 1);
      bar_wait_t<BAR_TICKS>(accf, sub_ph);
      tc_after();
      float xs = 0.0f;
      for (int half = 0; half < 2; ++half) {
        const int c0 = 2 * (2 * g + half), c1 = c0 + 1;
        const int sw0 = (c0 ^ (r & 7)) << 4, sw1 = (c1 ^ (r & 7)) << 4;
        float tot[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) tot[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
          if (half == 0) {
            bar_wait_t<BAR_TICKS>(hready + 8 * s, sub_ph);
            if (s == 0) bar_wait_t<BAR_TICKS>(scready, sub_ph);
          }
          uint32_t a[16];
          ld16(tl + s * DB + 16 * half, a);
          const unsigned char* h_row =
              sm + (s == 0 ? U256_H0 : (s == 1 ? 0 : (s == 2 ? U_HBOX : U_STG))) + r * 128;
          const float4* sc = reinterpret_cast<const float4*>(sm + U256_SC + s * (DB * 4) + (32 * g + 16 * half) * 4);
#pragma unroll
          for (int ch = 0; ch < 2; ++ch) {
            const uint4 hv = *reinterpret_cast<const uint4*>(h_row + (ch == 0 ? sw0 : sw1));
            const uint32_t hw[4] = {hv.x, hv.y, hv.z, hv.w};
            const float4 sc0 = sc[2 * ch], sc1 = sc[2 * ch + 1];
            const float scf[8] = {sc0.x, sc0.y, sc0.z, sc0.w, sc1.x, sc1.y, sc1.z, sc1.w};
#pragma unroll
            for (int p = 0; p < 4; ++p) {
              const int idx = ch * 4 + p;
              const uint32_t nv2 = f2bf2(nrm(lo(hw[p]), ri[s], scf[2 * p]), nrm(hi(hw[p]), ri[s], scf[2 * p + 1]));
              const uint32_t a2 = f2bf2(__uint_as_float(a[2 * idx]), __uint_as_float(a[2 * idx + 1]));
              const uint32_t sg2 = f2bf2(fast_sigmoid_v19<FAST_SIG>(lo(a2)),
                                         fast_sigmoid_v19<FAST_SIG>(hi(a2)));
              const uint32_t pr2 = mul_bf2(sg2, nv2);
              tot[2 * idx] = __fadd_rn(tot[2 * idx], lo(pr2));
              tot[2 * idx + 1] = __fadd_rn(tot[2 * idx + 1], hi(pr2));
            }
          }
        }
        uint32_t mp[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          mp[p] = f2bf2(__fmul_rn(tot[2 * p], 0.25f), __fmul_rn(tot[2 * p + 1], 0.25f));
          if constexpr (WRITE_BF16) {
            xs = __fadd_rn(xs, lo(mp[p]));
            xs = __fadd_rn(xs, hi(mp[p]));
          }
        }
        *reinterpret_cast<uint4*>(mx_row + sw0) = make_uint4(mp[0], mp[1], mp[2], mp[3]);
        *reinterpret_cast<uint4*>(mx_row + sw1) = make_uint4(mp[4], mp[5], mp[6], mp[7]);
      }
      if constexpr (WRITE_BF16) {
        if (sub == 0) xs0 = xs;
        else if (sub == 1) xs1 = xs;
        else if (sub == 2) xs2 = xs;
        else xs3 = xs;
      }
      if (sub < 3) {
        // Release Stage 0 + U256_H0 + TMEM immediately so Warp 8/9 overlap next subtile's kb=0 + H[0] + MMA with stores!
        tc_before();
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(mixdone);
      }
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      const int cc = tid & 7, r0 = tid >> 3;
      if constexpr (QUANT_MODE == 0) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          if (m0 + rr < M) {
            const uint4 v = *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4));
            st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, v);
          }
        }
      } else if constexpr (QUANT_MODE == 1) {
        // Direct Block-64 RHT4 + NVFP4 (exact bit-for-bit match to rht4_epi / thor_lane_quant_rht4_nvfp4!).
        // 100% 128-bit `uint4` (`st.global.cs.v4.u32`) coalesced streaming stores across MIXED, OUT_Q, and OUT_SF!
        constexpr int CP4_Q = (((D >> 4) + 3) & ~3) >> 2;  // 32 SfAtoms per 128-row tile
        uint32_t sf_steps[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          const bool valid = (m0 + rr) < M;
          const uint4 raw = valid ? *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          if constexpr (WRITE_BF16) {
            if (valid) st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, raw);
          }
          const uint32_t sf4 = upmix_rht4_nvfp4_step(raw, m0 + rr, jt, cc, act_gs, OUT_Q, valid);
          if (cc == 0) sf_steps[step] = sf4;
        }
        if (cc == 0) {
          const size_t sf_off = (((size_t)rt * (size_t)CP4_Q + (size_t)jt) << 9) + ((size_t)r0 << 4);
          st_cs_v4(OUT_SF + sf_off, make_uint4(sf_steps[0], sf_steps[1], sf_steps[2], sf_steps[3]));
        }
      } else {
        // Direct Block-32 MXFP8 (exact bit-for-bit match to rht4_epi / thor_lane_quant_mxfp8!).
        // 100% 128-bit `uint4` (`st.global.cs.v4.u32`) coalesced streaming stores across MIXED, OUT_Q, and OUT_SF!
        constexpr unsigned FULL = 0xffffffffu;
        constexpr int CP8_Q = (((D >> 5) + 3) & ~3) >> 2;  // 16 SfAtoms per 128-row tile
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          const bool valid = (m0 + rr) < M;
          const uint4 raw = valid ? *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          if constexpr (WRITE_BF16) {
            if (valid) st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, raw);
          }
          float amax = valid ? rht4_epi::blk8_bf16_absmax(raw) : 0.0f;
          amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 2));
          uint32_t e = 127u;
          float inv_s = 1.0f;
          rht4_epi::mxfp8_ue8m0_from_amax(amax, valid, e, inv_s);
          uint32_t w0 = 0u, w1 = 0u;
          if (valid) {
            w0 = rht4_epi::cvt_e4m3x4_f32(lo(raw.x) * inv_s, hi(raw.x) * inv_s,
                                          lo(raw.y) * inv_s, hi(raw.y) * inv_s);
            w1 = rht4_epi::cvt_e4m3x4_f32(lo(raw.z) * inv_s, hi(raw.z) * inv_s,
                                          lo(raw.w) * inv_s, hi(raw.w) * inv_s);
          }
          const uint32_t w2 = __shfl_down_sync(FULL, w0, 1);
          const uint32_t w3 = __shfl_down_sync(FULL, w1, 1);
          if (valid && (cc & 1) == 0) {
            st_cs_v4(OUT_Q + (long long)(m0 + rr) * D + jt * DB + cc * 8, make_uint4(w0, w1, w2, w3));
          }
          const uint32_t e_hi = __shfl_down_sync(FULL, e, 4);
          if (cc == 0) {
            const uint32_t pair16 = (e & 0xFFu) | ((e_hi & 0xFFu) << 8);
            if ((sub & 1) == 0) sf_mx8[step] = pair16;
            else sf_mx8[step] |= (pair16 << 16);
          }
        }
        if ((sub & 1) == 1 && cc == 0) {
          const size_t sf_off =
              (((size_t)rt * (size_t)CP8_Q + (size_t)(jt4 * 2 + (sub >> 1))) << 9) + ((size_t)r0 << 4);
          st_cs_v4(OUT_SF + sf_off, make_uint4(sf_mx8[0], sf_mx8[1], sf_mx8[2], sf_mx8[3]));
        }
      }
      if (sub < 3) {
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(subdone);
      }
    }
    if constexpr (WRITE_BF16) {
      if (XSM != nullptr) {
        if constexpr (V18_OPT) {
          float* const sm_xsm = reinterpret_cast<float*>(sm);
          sm_xsm[r * 13 + 0 + g] = xs0;
          sm_xsm[r * 13 + 2 + g] = xs1;
          sm_xsm[r * 13 + 4 + g] = xs2;
          sm_xsm[r * 13 + 6 + g] = xs3;
          asm volatile("bar.sync 1, 256;\n" ::: "memory");
          const int r_x = tid >> 1, h4 = tid & 1;
          if (m0 + r_x < M) {
            const float* const xp = sm_xsm + r_x * 13 + h4 * 4;
            const uint4 xv = make_uint4(__float_as_uint(xp[0]), __float_as_uint(xp[1]),
                                        __float_as_uint(xp[2]), __float_as_uint(xp[3]));
            st_cs_v4(XSM + (long long)(m0 + r_x) * (D / 32) + jt4 * 8 + h4 * 4, xv);
          }
        } else {
          const uint64_t pol_keep = evict_last();
          float* const sm_xsm = reinterpret_cast<float*>(sm);
          sm_xsm[r * 12 + 0 + g] = xs0;
          sm_xsm[r * 12 + 2 + g] = xs1;
          sm_xsm[r * 12 + 4 + g] = xs2;
          sm_xsm[r * 12 + 6 + g] = xs3;
          asm volatile("bar.sync 1, 256;\n" ::: "memory");
          const int r_x = tid >> 1, h4 = tid & 1;
          if (m0 + r_x < M) {
            const uint4 xv = *reinterpret_cast<const uint4*>(sm_xsm + r_x * 12 + h4 * 4);
            st_l2_hint_v4(XSM + (long long)(m0 + r_x) * (D / 32) + jt4 * 8 + h4 * 4, xv, pol_keep);
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 9) tm_dealloc(tm, 256);
#endif
}

// 2-kernel L2-pinned strip-fused writeback + MXFP8 down64 (BM64=64 rows/CTA, 512 threads, 134.1 KiB SMEM, 256 TMEM cols).
// Stage 1 (wb): all 16 warps split 64 rows evenly (4 rows/warp, 0% imbalance), streaming ld.global.cs on Y/SH/BR,
// L2::evict_last on H, exact RINV[64,4] to SMEM + L2-hot global RINV (zero PSS writes!).
// Stage 2 (down MXFP8): transposed W_down [128,32] x H_norm^T [64,32] via 4-stage TMA + tcgen05, warps 8..11 compute
// exact MXFP8 INJ in parallel with MMA, warps 0..3 transpose ACT in freed stage-0 SMEM to upmix_128's exact layout.
template <int WB_MODE, bool BR_BF16 = false, bool SH_BF16 = false>
__device__ __forceinline__ void wb_down_64_mx8_impl(
    __nv_bfloat16* H, const float* __restrict__ SCALE, const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
    const __nv_bfloat16* INJ_IN, __nv_bfloat16* INJ_OUT, float4* __restrict__ RINV, const void* __restrict__ BR,
    const float* __restrict__ Y, const float* __restrict__ WTS, long long RS, int WORLD, int ZERO, int M, float eps,
    int N, const CUtensorMap* tmh64) {
#if TF_TH_TC
  extern __shared__ __align__(1024) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = blockIdx.x, m0 = rt_64 * BM64;
  const uint64_t pol_keep = evict_last();

  // ---- Stage 1: Writeback (16 warps x 4 rows = 64 rows, 0% imbalance, zero PSS writes!) ----
  {
    float4* const sm_rinv = reinterpret_cast<float4*>(sm + WD_RINV);
#pragma unroll 1
    for (int ir = 0; ir < 4; ++ir) {
      const int r_local = warp * 4 + ir;
      const int row = m0 + r_local;
      if (row >= M) {
        if (lane == 0) sm_rinv[r_local] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        continue;
      }
      float inj_r[4];
      if constexpr (WB_MODE != 0) {
        const uint2 iv2 = *reinterpret_cast<const uint2*>(INJ_IN + (long long)row * S);
        inj_r[0] = lo(iv2.x);
        inj_r[1] = hi(iv2.x);
        inj_r[2] = lo(iv2.y);
        inj_r[3] = hi(iv2.y);
      }
      float wts_r[SLOTS_D8];
      if constexpr (WB_MODE == 2) {
        const float* wp = WTS + (long long)row * SLOTS_D8;
#pragma unroll
        for (int k = 0; k < SLOTS_D8; ++k) wts_r[k] = __ldg(wp + k);
      }
      float tot_s[S] = {0.0f, 0.0f, 0.0f, 0.0f};
      if constexpr (WB_MODE == 0 || (WB_MODE == 4 && BR_BF16)) {
        // Software-pipelined 2-stage slice prefetch: overlap slice c+1's H[0..3] (+ BR) DRAM loads with slice c's math & warp shuffles!
        uint4 hs_cur[S];
        uint4 bv_cur = make_uint4(0u, 0u, 0u, 0u);
        {
          const int d0 = lane * 8;
          if constexpr (WB_MODE == 4 && BR_BF16) {
            bv_cur = ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)row * D + d0);
          }
          const long long at0 = (long long)row * W + d0;
#pragma unroll
          for (int s = 0; s < S; ++s) hs_cur[s] = ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
        }
#pragma unroll 1
        for (int c = 0; c < NC; ++c) {
          uint4 hs_nxt[S];
          uint4 bv_nxt = make_uint4(0u, 0u, 0u, 0u);
          if (c + 1 < NC) {
            const int d1 = (c + 1) * 256 + lane * 8;
            if constexpr (WB_MODE == 4 && BR_BF16) {
              bv_nxt = ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)row * D + d1);
            }
            const long long at1 = (long long)row * W + d1;
#pragma unroll
            for (int s = 0; s < S; ++s) hs_nxt[s] = ld_l2_hint_v4(H + at1 + (long long)s * D, pol_keep);
          }
          float br[8];
          if constexpr (WB_MODE == 4 && BR_BF16) {
            br[0] = lo(bv_cur.x); br[1] = hi(bv_cur.x); br[2] = lo(bv_cur.y); br[3] = hi(bv_cur.y);
            br[4] = lo(bv_cur.z); br[5] = hi(bv_cur.z); br[6] = lo(bv_cur.w); br[7] = hi(bv_cur.w);
            if (ZERO) {
#pragma unroll
              for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
            }
          }
          const long long at0 = (long long)row * W + c * 256 + lane * 8;
#pragma unroll
          for (int s = 0; s < S; ++s) {
            const uint4 hs = hs_cur[s];
            float hv[8], ss[8];
            if constexpr (WB_MODE == 0) {
              hv[0] = lo(hs.x); hv[1] = hi(hs.x); hv[2] = lo(hs.y); hv[3] = hi(hs.y);
              hv[4] = lo(hs.z); hv[5] = hi(hs.z); hv[6] = lo(hs.w); hv[7] = hi(hs.w);
            } else {
              const float iv = inj_r[s];
              const uint4 packed = make_uint4(
                  f2bf2(__fmaf_rn(br[0], iv, lo(hs.x)), __fmaf_rn(br[1], iv, hi(hs.x))),
                  f2bf2(__fmaf_rn(br[2], iv, lo(hs.y)), __fmaf_rn(br[3], iv, hi(hs.y))),
                  f2bf2(__fmaf_rn(br[4], iv, lo(hs.z)), __fmaf_rn(br[5], iv, hi(hs.z))),
                  f2bf2(__fmaf_rn(br[6], iv, lo(hs.w)), __fmaf_rn(br[7], iv, hi(hs.w))));
              st_l2_hint_v4(H + at0 + (long long)s * D, packed, pol_keep);
              hv[0] = lo(packed.x); hv[1] = hi(packed.x); hv[2] = lo(packed.y); hv[3] = hi(packed.y);
              hv[4] = lo(packed.z); hv[5] = hi(packed.z); hv[6] = lo(packed.w); hv[7] = hi(packed.w);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
            const float slice_tot = slice_sum_vec8(ss);
            if (lane == 0) tot_s[s] = __fadd_rn(tot_s[s], slice_tot);
          }
          if (c + 1 < NC) {
            bv_cur = bv_nxt;
#pragma unroll
            for (int s = 0; s < S; ++s) hs_cur[s] = hs_nxt[s];
          }
        }
      } else {
#pragma unroll 1
        for (int c = 0; c < NC; ++c) {
          const int d0 = c * 256 + lane * 8;
          const long long at0 = (long long)row * W + d0;
          float br[8];
          uint4 hs_all[S];
          if constexpr (WB_MODE == 4) {
            const float* brf = reinterpret_cast<const float*>(BR);
            // Pre-issue BR[0] and ALL 4 streams of H in one memory-level-parallel burst!
            const float4 a0 = ld_cs_f4(brf + (long long)row * D + d0);
            const float4 a1 = ld_cs_f4(brf + (long long)row * D + d0 + 4);
#pragma unroll
            for (int s = 0; s < S; ++s) hs_all[s] = ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
            br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
            br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
            for (int k = 1; k < WORLD - ZERO; ++k) {
              const float4 b0 = ld_cs_f4(brf + k * RS + (long long)row * D + d0);
              const float4 b1 = ld_cs_f4(brf + k * RS + (long long)row * D + d0 + 4);
              br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
              br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
              br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
              br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
            }
            if (ZERO) {
#pragma unroll
              for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
          } else if constexpr (WB_MODE == 2) {
            const __nv_bfloat16* y16_base =
                reinterpret_cast<const __nv_bfloat16*>(Y) + (long long)row * SLOTS_D8 * 2 * D + D + d0;
            // Pattern E MLP burst: pre-issue ALL 8 Y loads + SH load + ALL 4 H loads before first FMA!
            // Collapses 5 sequential DRAM round-trips per slice into 1 overlapped wave (0 spills <= 128 regs).
            uint4 yv[TOPK_D8];
#pragma unroll
            for (int k = 0; k < TOPK_D8; ++k) yv[k] = ld_cs_v4(y16_base + (long long)k * 2 * D);
            uint4 sv = make_uint4(0u, 0u, 0u, 0u);
            float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if constexpr (SH_BF16) {
              sv = ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)row * D + d0);
            } else {
              const float* sh_src = BR != nullptr ? (reinterpret_cast<const float*>(BR) + (long long)row * D + d0)
                                                  : (Y + ((long long)row * SLOTS_D8 + TOPK_D8) * D + d0);
              s0 = ld_cs_f4(sh_src);
              s1 = ld_cs_f4(sh_src + 4);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) hs_all[s] = ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = 0.0f;
#pragma unroll
            for (int k = 0; k < TOPK_D8; ++k) {
              const float wt = wts_r[k];
              br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
              br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
              br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
              br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
            }
            const float wt8 = wts_r[TOPK_D8];
            if constexpr (SH_BF16) {
              br[0] = __fmaf_rn(lo(sv.x), wt8, br[0]); br[1] = __fmaf_rn(hi(sv.x), wt8, br[1]);
              br[2] = __fmaf_rn(lo(sv.y), wt8, br[2]); br[3] = __fmaf_rn(hi(sv.y), wt8, br[3]);
              br[4] = __fmaf_rn(lo(sv.z), wt8, br[4]); br[5] = __fmaf_rn(hi(sv.z), wt8, br[5]);
              br[6] = __fmaf_rn(lo(sv.w), wt8, br[6]); br[7] = __fmaf_rn(hi(sv.w), wt8, br[7]);
            } else {
              br[0] = __fmaf_rn(s0.x, wt8, br[0]); br[1] = __fmaf_rn(s0.y, wt8, br[1]);
              br[2] = __fmaf_rn(s0.z, wt8, br[2]); br[3] = __fmaf_rn(s0.w, wt8, br[3]);
              br[4] = __fmaf_rn(s1.x, wt8, br[4]); br[5] = __fmaf_rn(s1.y, wt8, br[5]);
              br[6] = __fmaf_rn(s1.z, wt8, br[6]); br[7] = __fmaf_rn(s1.w, wt8, br[7]);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
          }
#pragma unroll
          for (int s = 0; s < S; ++s) {
            const uint4 hs = hs_all[s];
            const float iv = inj_r[s];
            const uint4 packed = make_uint4(
                f2bf2(__fmaf_rn(br[0], iv, lo(hs.x)), __fmaf_rn(br[1], iv, hi(hs.x))),
                f2bf2(__fmaf_rn(br[2], iv, lo(hs.y)), __fmaf_rn(br[3], iv, hi(hs.y))),
                f2bf2(__fmaf_rn(br[4], iv, lo(hs.z)), __fmaf_rn(br[5], iv, hi(hs.z))),
                f2bf2(__fmaf_rn(br[6], iv, lo(hs.w)), __fmaf_rn(br[7], iv, hi(hs.w))));
            st_l2_hint_v4(H + at0 + (long long)s * D, packed, pol_keep);
            const float hv[8] = {lo(packed.x), hi(packed.x), lo(packed.y), hi(packed.y),
                                 lo(packed.z), hi(packed.z), lo(packed.w), hi(packed.w)};
            float ss[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
            const float slice_tot = slice_sum_vec8(ss);
            if (lane == 0) tot_s[s] = __fadd_rn(tot_s[s], slice_tot);
          }
        }
      }
      if (lane == 0) {
        float ri[S];
#pragma unroll
        for (int s = 0; s < S; ++s) {
          ri[s] = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(tot_s[s], (float)D), eps)));
        }
        const float4 ri4 = make_float4(ri[0], ri[1], ri[2], ri[3]);
        sm_rinv[r_local] = ri4;
        RINV[row] = ri4;
      }
    }
  }

  // ---- Proxy fence (generic st.global -> async TMA global read) + barrier/SFH/TMEM setup ----
  if constexpr (WB_MODE != 0) {
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  const bool do_inj = N > LOW;
  const uint32_t base = su32(sm);
  const uint32_t full = base + WD_BAR, aready = full + 8 * WD_STAGES, empty = aready + 8 * WD_STAGES;
  const uint32_t accf = empty + 8 * WD_STAGES;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + WD_BAR + 13 * 8);
  if (tid == 0) {
    const uint32_t empty_cnt = do_inj ? 129u : 1u;
    for (int i = 0; i < WD_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(aready + 8 * i, 128);
      bar_init(empty + 8 * i, empty_cnt);
    }
    bar_init(accf, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (tid < 128) {
    // Initialize rows 64..127 of WD_SFH (bytes 8..15 of each 16B row in the 512B SfAtom) to neutral 127u once.
    const int st = tid >> 5, rr = tid & 31;
    *reinterpret_cast<uint2*>(sm + st * WD_STG + WD_SFH + rr * 16 + 8) = make_uint2(0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 13) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;

  // ---- Stage 2: Transposed MXFP8 down (W_down [128,32] x H_norm^T [64,32]) ----
  if (warp == 12) {
    if (lane == 0) {
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % WD_STAGES;
        bar_wait(empty + 8 * st, ((kb / WD_STAGES) & 1) ^ 1);
        const uint32_t stg = base + st * WD_STG;
        bar_expect(full + 8 * st, BM64 * BK * 2 + 2 * M8_TILE + SC_BLK);
        tma2d_hint(stg + WD_RAW, tmh64, kb * BK, m0, full + 8 * st, pol_keep);
        bulk_g2s_hint(stg + WD_B, WT + (long long)kb * (2 * M8_TILE), 2 * M8_TILE, full + 8 * st, pol_keep);
        bulk_g2s(base + WD_SC + st * SC_BLK, SCALE + kb * BK, SC_BLK, full + 8 * st);
      }
    }
  } else if (warp == 13) {
    const uint32_t id64_0 = idesc_mxf8(BM64, 0), id64_1 = idesc_mxf8(BM64, 1);
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % WD_STAGES;
      bar_wait(aready + 8 * st, (kb / WD_STAGES) & 1);
      tc_after();
      const uint32_t stg = base + st * WD_STG;
      const uint32_t b0_a = stg + WD_B;
      const uint32_t b1_a = stg + WD_B + M8_TILE;
      const uint32_t tsfh = tm + 192 + (uint32_t)(st * 4);
      const uint32_t tsfw0 = tm + 208 + (uint32_t)(st * 4);
      const uint32_t tsfw1 = tm + 224 + (uint32_t)(st * 4);
      cp_sf_e(tsfh, sdesc_sf(stg + WD_SFH));
      cp_sf_e(tsfw0, sdesc_sf(b0_a + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfw1, sdesc_sf(b1_a + M8_B0_BYTES + M8_B1_BYTES));
      const uint64_t bd0 = kdesc(stg + WD_H8, BM64, 0);
      const uint64_t bd1 = kdesc(stg + WD_H8, BM64, 1);
      const uint32_t acc0 = kb > 0 ? 1u : 0u;
      mma_mxf8_e(tm, kdesc(b0_a, S2_TN0, 0), bd0, id64_0, tsfw0, tsfh, acc0);
      mma_mxf8_e(tm + BM64, kdesc(b1_a, S2_TN0, 0), bd0, id64_0, tsfw1, tsfh, acc0);
      mma_mxf8_e(tm, kdesc(b0_a, S2_TN0, 1), bd1, id64_1, tsfw0, tsfh, 1u);
      mma_mxf8_e(tm + BM64, kdesc(b1_a, S2_TN0, 1), bd1, id64_1, tsfw1, tsfh, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
  } else if (warp >= 4 && warp < 8) {
    const int p = tid - 128, r = p & 63, kh = p >> 6, row = m0 + r;
    const bool ok = row < M;
    const int sfa_base = (r & 31) * 16 + (r >> 5) * 4;
    const float4 ri4 = reinterpret_cast<const float4*>(sm + WD_RINV)[r];
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    for (int kb = 0; kb < NKB; ++kb) {
      const int st = kb % WD_STAGES, sx = kb / PERS;
      const float rv = sx == 0 ? ri[0] : sx == 1 ? ri[1] : sx == 2 ? ri[2] : ri[3];
      const float4* sc = reinterpret_cast<const float4*>(sm + WD_SC + st * SC_BLK) + kh * 8;
      bar_wait(full + 8 * st, (kb / WD_STAGES) & 1);
      const unsigned char* raw = sm + st * WD_STG + WD_RAW + r * 128;
      unsigned char* a = sm + st * WD_STG + WD_H8;
      unsigned char* sfa = sm + st * WD_STG + WD_SFH;
      float f[32];
      float amax = 0.0f;
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const uint4 v =
            ok ? *reinterpret_cast<const uint4*>(raw + (((kh * 4 + g) ^ (r & 7)) << 4)) : make_uint4(0, 0, 0, 0);
        const float4 s0 = sc[2 * g], s1 = sc[2 * g + 1];
        f[8 * g + 0] = nrm(lo(v.x), rv, s0.x); f[8 * g + 1] = nrm(hi(v.x), rv, s0.y);
        f[8 * g + 2] = nrm(lo(v.y), rv, s0.z); f[8 * g + 3] = nrm(hi(v.y), rv, s0.w);
        f[8 * g + 4] = nrm(lo(v.z), rv, s1.x); f[8 * g + 5] = nrm(hi(v.z), rv, s1.y);
        f[8 * g + 6] = nrm(lo(v.w), rv, s1.z); f[8 * g + 7] = nrm(hi(v.w), rv, s1.w);
#pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[8 * g + i]));
      }
      uint32_t e = 127u;
      float inv_s = 1.0f;
      if (ok && amax > 0.0f) {
        const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
        e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
        e = min(max(e, 1u), 254u);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
      }
#pragma unroll
      for (int h16 = 0; h16 < 2; ++h16) {
        const int b0 = 16 * h16;
        uint32_t q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          q[j] = f4_to_e4m3x4_hc(f[b0 + 4 * j + 0] * inv_s, f[b0 + 4 * j + 1] * inv_s,
                                 f[b0 + 4 * j + 2] * inv_s, f[b0 + 4 * j + 3] * inv_s);
        }
        *reinterpret_cast<uint4*>(a + off_fp8(BM64, r, kh * 32 + b0)) = make_uint4(q[0], q[1], q[2], q[3]);
      }
      sfa[sfa_base + kh] = static_cast<uint8_t>(e);
      sfa[sfa_base + 2 + kh] = static_cast<uint8_t>(127u);
      proxy_fence();
      bar_arrive(aready + 8 * st);
    }
  } else if (warp >= 8 && warp < 12) {
    if (do_inj) {
      const int p = tid - 256, r = p & 63, kh = p >> 6, row = m0 + r;
      const bool ok = row < M;
      const int sfh_idx = (r & 31) * 16 + (r >> 5) * 4 + kh;
      float acc[S] = {0.0f, 0.0f, 0.0f, 0.0f};
      for (int kb = 0; kb < NKB; ++kb) {
        const int st = kb % WD_STAGES;
        bar_wait(aready + 8 * st, (kb / WD_STAGES) & 1);
        if (ok) {
          const unsigned char* stg_p = sm + st * WD_STG;
          const uint4 h0 = *reinterpret_cast<const uint4*>(stg_p + WD_H8 + off_fp8(BM64, r, kh * 32));
          const uint4 h1 = *reinterpret_cast<const uint4*>(stg_p + WD_H8 + off_fp8(BM64, r, kh * 32 + 16));
          const int e_h = static_cast<int>(stg_p[WD_SFH + sfh_idx]);
          uint32_t hp[16];
          e4m3_to_bf16x2_pair(h0.x, hp[0], hp[1]);
          e4m3_to_bf16x2_pair(h0.y, hp[2], hp[3]);
          e4m3_to_bf16x2_pair(h0.z, hp[4], hp[5]);
          e4m3_to_bf16x2_pair(h0.w, hp[6], hp[7]);
          e4m3_to_bf16x2_pair(h1.x, hp[8], hp[9]);
          e4m3_to_bf16x2_pair(h1.y, hp[10], hp[11]);
          e4m3_to_bf16x2_pair(h1.z, hp[12], hp[13]);
          e4m3_to_bf16x2_pair(h1.w, hp[14], hp[15]);
          const unsigned char* b1 = stg_p + WD_B + M8_TILE + M8_B0_BYTES;
          const unsigned char* sfb1 = b1 + M8_B1_BYTES + M8_SF_BYTES;
#pragma unroll
          for (int j = 0; j < S; ++j) {
            if (LOW + j < N) {
              const uint4 w0 = *reinterpret_cast<const uint4*>(b1 + (kh * 2 + 0) * (S2_TN1 * 16) + j * 16);
              const uint4 w1 = *reinterpret_cast<const uint4*>(b1 + (kh * 2 + 1) * (S2_TN1 * 16) + j * 16);
              const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
              float dot = 0.0f;
#pragma unroll
              for (int k4 = 0; k4 < 8; ++k4) {
                uint32_t wp0, wp1;
                e4m3_to_bf16x2_pair(ww[k4], wp0, wp1);
                dot = __fmaf_rn(lo(hp[2 * k4 + 0]), lo(wp0), dot);
                dot = __fmaf_rn(hi(hp[2 * k4 + 0]), hi(wp0), dot);
                dot = __fmaf_rn(lo(hp[2 * k4 + 1]), lo(wp1), dot);
                dot = __fmaf_rn(hi(hp[2 * k4 + 1]), hi(wp1), dot);
              }
              const int exp_tot = e_h + static_cast<int>(sfb1[j * 16 + kh]) - 127;
              const float sc = (exp_tot >= 1 && exp_tot <= 254)
                                   ? __uint_as_float(static_cast<uint32_t>(exp_tot) << 23)
                                   : ldexpf(1.0f, exp_tot - 127);
              acc[j] = __fmaf_rn(dot, sc, acc[j]);
            }
          }
        }
        bar_arrive(empty + 8 * st);
      }
      // After kb=127 all warps 4..7 have long finished reading WD_RINV; reuse WD_RINV for kh=0+kh=1 reduction.
      float4* const inj_red = reinterpret_cast<float4*>(sm + WD_RINV);
      if (kh == 1) inj_red[r] = make_float4(acc[0], acc[1], acc[2], acc[3]);
      asm volatile("bar.sync 2, 128;\n" ::: "memory");
      if (kh == 0 && ok) {
        const float4 hi_acc = inj_red[r];
        const float tot[S] = {__fadd_rn(acc[0], hi_acc.x), __fadd_rn(acc[1], hi_acc.y), __fadd_rn(acc[2], hi_acc.z),
                              __fadd_rn(acc[3], hi_acc.w)};
#pragma unroll
        for (int j = 0; j < S; ++j) {
          if (LOW + j < N) {
            const float v = rbf(__fmul_rn(rbf(tot[j]), 0.25f));
            INJ_OUT[(long long)row * S + j] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
        }
      }
    }
  } else if (warp < 4) {
    // Epilogue warps 0..3: thread tid = output col (0..127), TMEM cols 0..63 (ct=0) and 64..127 (ct=1) = batch rows 0..63.
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const int cg_w = tid >> 3, sub_w = tid & 7;
    const int rt_128 = rt_64 >> 1;
    const int r_64_out = (warp & 1) * 32 + lane;
    const int r_128 = ((rt_64 & 1) << 6) + r_64_out;
    const int cg_out0 = warp >> 1;
    bar_wait(accf, 0);
    // Guarantee stage 0 (sm + 0..16,383) is completely released by both warp 13 and warps 8..11 (kb=124, parity 1).
    bar_wait(empty + 8 * 0, 1);
    tc_after();
    // Both ct=0 (sm + 0..16,383) and ct=1 (sm + 16,384..32,767) fit inside freed stage 0 (33,792 B) -> 1 bar.sync total!
    static_assert(WD_STG >= 32768, "stage 0 holds both 16 KiB ACT transpose halves");
    uint16_t* const sm_t0 = reinterpret_cast<uint16_t*>(sm);
#pragma unroll 1
    for (int ct = 0; ct < 2; ++ct) {
      uint16_t* const sm_t = sm_t0 + ct * (BM64 * 128);
#pragma unroll 1
      for (int rq = 0; rq < 4; ++rq) {
        uint32_t u[16];
        ld16(tl + ct * BM64 + rq * 16, u);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
          const int r_64 = rq * 16 + i;
          const float v = rbf(__fmul_rn(rbf(__uint_as_float(u[i])), 0.25f));
          sm_t[r_64 * 128 + ((cg_w ^ (r_64 & 7)) << 3) + sub_w] =
              __bfloat16_as_ushort(__float2bfloat16_rn(rbf(tf_silu(v))));
        }
      }
    }
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
#pragma unroll 1
    for (int ct = 0; ct < 2; ++ct) {
      const unsigned char* const sm_c = sm + ct * 16384;
#pragma unroll
      for (int step = 0; step < 8; ++step) {
        const int cg = cg_out0 + step * 2;
        const uint4 v = *reinterpret_cast<const uint4*>(sm_c + r_64_out * 256 + ((cg ^ (r_64_out & 7)) << 4));
        const int kb_up = ct * 2 + (cg >> 3);
        const int kg_up = cg & 7;
        ACT[((long long)(rt_128 * UKB + kb_up) * ACT_BLK + (long long)kg_up * (BM * 16) + r_128 * 16) / 16] = v;
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 13) tm_dealloc(tm, 256);
#endif
}

// Exact bit-identical direct-RINV reduction across NC=8 warps in ascending c=0..7 order (128 B static SMEM, 0 TMEM).
// Matches rinv_of(PSS, r, st, eps) with 0 bit diffs and writes RINV[r] via L2::evict_last for down_mx8_64_rinv + upmix_d8!
__device__ __forceinline__ void emit_rinv_from_smem(float4* __restrict__ RINV, int r, int c, int lane,
                                                    const float (&pss_s)[S], float eps, uint64_t pol_keep) {
  __shared__ __align__(16) float sm_pss[NC][S];
  if (lane == 0) {
    *reinterpret_cast<float4*>(&sm_pss[c][0]) = make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
  }
  __syncthreads();
  if (c == 0) {
    float ri = 0.0f;
    if (lane < S) {
      float total = 0.0f;
#pragma unroll
      for (int k = 0; k < NC; ++k) total = __fadd_rn(total, sm_pss[k][lane]);
      ri = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
    }
    const float r0 = __shfl_sync(0xffffffffu, ri, 0);
    const float r1 = __shfl_sync(0xffffffffu, ri, 1);
    const float r2 = __shfl_sync(0xffffffffu, ri, 2);
    const float r3 = __shfl_sync(0xffffffffu, ri, 3);
    if (lane == 0) {
#if TF_TH_TC
      st_l2_hint_v4(RINV + r,
                    make_uint4(__float_as_uint(r0), __float_as_uint(r1), __float_as_uint(r2), __float_as_uint(r3)),
                    pol_keep);
#else
      (void)pol_keep;
      RINV[r] = make_float4(r0, r1, r2, r3);
#endif
    }
  }
}

// V15-P2b: Emit one stream's normalized OCP MXFP8 (E4M3 + SfAtom UE8M0) directly from register-resident H_bf16!
// Bit-identical to down_mx8_64_s4_impl's nrm + 32-elem amax + UE8M0 + f4_to_e4m3x4_hc (0 bit diffs, 0 extra H reads!).
__device__ __forceinline__ void emit_mx8_stream_d8(uint4 h_pack, float rv, int s, int r, int c, int lane, long long at0,
                                                   int d0, const float* __restrict__ SCALE,
                                                   uint8_t* __restrict__ H_MX8, uint8_t* __restrict__ H_SF,
                                                   uint64_t pol_keep) {
  constexpr unsigned FULL = 0xffffffffu;
  const float4 sc0 = __ldg(reinterpret_cast<const float4*>(SCALE + s * D + d0));
  const float4 sc1 = __ldg(reinterpret_cast<const float4*>(SCALE + s * D + d0 + 4));
  const float f0 = nrm(lo(h_pack.x), rv, sc0.x), f1 = nrm(hi(h_pack.x), rv, sc0.y);
  const float f2 = nrm(lo(h_pack.y), rv, sc0.z), f3 = nrm(hi(h_pack.y), rv, sc0.w);
  const float f4 = nrm(lo(h_pack.z), rv, sc1.x), f5 = nrm(hi(h_pack.z), rv, sc1.y);
  const float f6 = nrm(lo(h_pack.w), rv, sc1.z), f7 = nrm(hi(h_pack.w), rv, sc1.w);
  const float m0 = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
  const float m1 = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
  float amax = fmaxf(m0, m1);
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 2));
  uint32_t e = 127u;
  float inv_s = 1.0f;
  if (amax > 0.0f) {
    const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
    e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
    e = min(max(e, 1u), 254u);
    inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
  }
#if TF_TH_TC
  const uint32_t q0 = f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s);
  const uint32_t q1 = f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s);
#else
  const uint32_t q0 = 0u, q1 = 0u;
  (void)inv_s;
#endif
  const uint32_t q2 = __shfl_down_sync(FULL, q0, 1);
  const uint32_t q3 = __shfl_down_sync(FULL, q1, 1);
  if ((lane & 1) == 0) {
#if TF_TH_TC
    st_l2_hint_v4(H_MX8 + at0 + (long long)s * D, make_uint4(q0, q1, q2, q3), pol_keep);
#else
    (void)pol_keep;
    *reinterpret_cast<uint4*>(H_MX8 + at0 + (long long)s * D) = make_uint4(q0, q1, q2, q3);
#endif
  }
  const uint32_t e1 = __shfl_down_sync(FULL, e, 4);
  const uint32_t e2 = __shfl_down_sync(FULL, e, 8);
  const uint32_t e3 = __shfl_down_sync(FULL, e, 12);
  if ((lane & 15) == 0) {
    const uint32_t sf4 = (e & 0xFFu) | ((e1 & 0xFFu) << 8) | ((e2 & 0xFFu) << 16) | ((e3 & 0xFFu) << 24);
    const int k128 = s * 16 + c * 2 + (lane >> 4);
    const int rt = r >> 7, rr = r & 127;
    const long long sf_off = ((long long)rt * F8_NK128 + k128) * M8_SF_BYTES + (rr & 31) * 16 + (rr >> 5) * 4;
#if TF_TH_TC
    st_l2_hint_u32(H_SF + sf_off, sf4, pol_keep);
#else
    *reinterpret_cast<uint32_t*>(H_SF + sf_off) = sf4;
#endif
  }
}

__device__ __forceinline__ void emit_rinv_and_mx8_from_smem(
    float4* __restrict__ RINV, const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
    uint8_t* __restrict__ H_SF, const uint4& h0, const uint4& h1, const uint4& h2, const uint4& h3, int r, int c,
    int lane, long long at0, int d0, const float (&pss_s)[S], float eps, uint64_t pol_keep) {
  __shared__ __align__(16) float sm_pss[NC][S];
  if (lane == 0) {
    *reinterpret_cast<float4*>(&sm_pss[c][0]) = make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
  }
  __syncthreads();
  if (c == 0) {
    float ri = 0.0f;
    if (lane < S) {
      float total = 0.0f;
#pragma unroll
      for (int k = 0; k < NC; ++k) total = __fadd_rn(total, sm_pss[k][lane]);
      ri = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
    }
    const float r0 = __shfl_sync(0xffffffffu, ri, 0);
    const float r1 = __shfl_sync(0xffffffffu, ri, 1);
    const float r2 = __shfl_sync(0xffffffffu, ri, 2);
    const float r3 = __shfl_sync(0xffffffffu, ri, 3);
    if (lane == 0) {
      *reinterpret_cast<float4*>(&sm_pss[0][0]) = make_float4(r0, r1, r2, r3);
#if TF_TH_TC
      st_l2_hint_v4(RINV + r,
                    make_uint4(__float_as_uint(r0), __float_as_uint(r1), __float_as_uint(r2), __float_as_uint(r3)),
                    pol_keep);
#else
      (void)pol_keep;
      RINV[r] = make_float4(r0, r1, r2, r3);
#endif
    }
  }
  __syncthreads();
  const float4 ri4 = *reinterpret_cast<const float4*>(&sm_pss[0][0]);
  emit_mx8_stream_d8(h0, ri4.x, 0, r, c, lane, at0, d0, SCALE, H_MX8, H_SF, pol_keep);
  emit_mx8_stream_d8(h1, ri4.y, 1, r, c, lane, at0, d0, SCALE, H_MX8, H_SF, pol_keep);
  emit_mx8_stream_d8(h2, ri4.z, 2, r, c, lane, at0, d0, SCALE, H_MX8, H_SF, pol_keep);
  emit_mx8_stream_d8(h3, ri4.w, 3, r, c, lane, at0, d0, SCALE, H_MX8, H_SF, pol_keep);
}

__device__ __forceinline__ void emit_mx8_tail_sf_d8(uint8_t* __restrict__ H_SF, int r, int c, int lane,
                                                    uint64_t pol_keep) {
  if ((lane & 15) == 0) {
    const int rt = r >> 7, rr = r & 127;
    const int lane_sf_off = (rr & 31) * 16 + (rr >> 5) * 4;
    const int k_sub = c * 2 + (lane >> 4);
#pragma unroll
    for (int s = 0; s < S; ++s) {
      const int k128 = s * 16 + k_sub;
      const long long sf_off = ((long long)rt * F8_NK128 + k128) * M8_SF_BYTES + lane_sf_off;
#if TF_TH_TC
      st_l2_hint_u32(H_SF + sf_off, 0x7f7f7f7fu, pol_keep);
#else
      (void)pol_keep;
      *reinterpret_cast<uint32_t*>(H_SF + sf_off) = 0x7f7f7f7fu;
#endif
    }
  }
}

template <int MODE, bool Y16 = false, bool BR_BF16 = false, bool SH_BF16 = false, bool WRITE_RINV = false,
          bool WRITE_MX8 = false, bool DISCARD_L2 = false>
__device__ __forceinline__ void wb_vec_impl(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                            float4* __restrict__ RINV, const void* __restrict__ BR,
                                            const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                            const float* __restrict__ WTS, long long RS, int WORLD, int TOPK, int SLOTS,
                                            int ZERO, float eps, const float* __restrict__ SCALE = nullptr,
                                            uint8_t* __restrict__ H_MX8 = nullptr, uint8_t* __restrict__ H_SF = nullptr,
                                            int M_ROWS = 0) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
  const long long at0 = (long long)r * W + d0;
#if TF_TH_TC
  const uint64_t pol_keep = evict_last();
  const uint64_t pol_evict = WRITE_RINV ? evict_first() : 0ull;
#else
  const uint64_t pol_keep = 0ull;
  const uint64_t pol_evict = 0ull;
#endif
  if constexpr (WRITE_MX8) {
    if (r >= M_ROWS) {
      emit_mx8_tail_sf_d8(H_SF, r, c, lane, pol_keep);
      return;
    }
  }
  if constexpr (MODE == 0) {
    uint4 hs[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
#if TF_TH_TC
      hs[s] = WRITE_RINV ? ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep)
                         : ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
      hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
    }
    float pss_s[S];
#pragma unroll
    for (int s = 0; s < S; ++s) {
      float hv[8], ss[8];
      hv[0] = lo(hs[s].x); hv[1] = hi(hs[s].x); hv[2] = lo(hs[s].y); hv[3] = hi(hs[s].y);
      hv[4] = lo(hs[s].z); hv[5] = hi(hs[s].z); hv[6] = lo(hs[s].w); hv[7] = hi(hs[s].w);
#pragma unroll
      for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
      pss_s[s] = slice_sum_vec8(ss);
    }
    if constexpr (WRITE_MX8) {
      emit_rinv_and_mx8_from_smem(RINV, SCALE, H_MX8, H_SF, hs[0], hs[1], hs[2], hs[3], r, c, lane, at0, d0, pss_s, eps,
                                  pol_keep);
    } else if constexpr (WRITE_RINV) {
      emit_rinv_from_smem(RINV, r, c, lane, pss_s, eps, pol_keep);
    } else {
      if (lane == 0) {
        *reinterpret_cast<float4*>(PSS + ((long long)r * NC + c) * S) =
            make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
      }
    }
    return;
  }

  // Stream single-use branch/expert outputs via L1::no_allocate + L2::256B + L2::evict_first (WRITE_RINV) FIRST so they
  // never evict H_strip from L2, and pre-issue ALL 4 streams of H via L2::256B + L2::evict_last in one burst before FMAs!
  float br[8];
  uint4 hs[S];
  const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r * S));
  if constexpr (MODE == 4) {
    if constexpr (BR_BF16) {
#if TF_TH_TC
      const uint4 bv = WRITE_RINV ? ld_evict_256_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0, pol_evict)
                                  : ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
#pragma unroll
      for (int s = 0; s < S; ++s) {
        hs[s] = WRITE_RINV ? ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep)
                           : ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
      }
#else
      const uint4 bv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
      br[0] = lo(bv.x); br[1] = hi(bv.x); br[2] = lo(bv.y); br[3] = hi(bv.y);
      br[4] = lo(bv.z); br[5] = hi(bv.z); br[6] = lo(bv.w); br[7] = hi(bv.w);
      if constexpr (DISCARD_L2) {
        __syncwarp();
        if ((lane & 7) == 0 && WORLD == 1) {
          v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
        }
      }
      if (ZERO) {
#pragma unroll
        for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
      }
    } else {
      const float* brf = reinterpret_cast<const float*>(BR);
#if TF_TH_TC
      const float4 a0 = WRITE_RINV ? ld_evict_256_f4(brf + (long long)r * D + d0, pol_evict)
                                   : ld_cs_f4(brf + (long long)r * D + d0);
      const float4 a1 = WRITE_RINV ? ld_evict_256_f4(brf + (long long)r * D + d0 + 4, pol_evict)
                                   : ld_cs_f4(brf + (long long)r * D + d0 + 4);
#pragma unroll
      for (int s = 0; s < S; ++s) {
        hs[s] = WRITE_RINV ? ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep)
                           : ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
      }
#else
      const float4 a0 = *reinterpret_cast<const float4*>(brf + (long long)r * D + d0);
      const float4 a1 = *reinterpret_cast<const float4*>(brf + (long long)r * D + d0 + 4);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
      br[0] = a0.x; br[1] = a0.y; br[2] = a0.z; br[3] = a0.w;
      br[4] = a1.x; br[5] = a1.y; br[6] = a1.z; br[7] = a1.w;
      for (int k = 1; k < WORLD - ZERO; ++k) {
#if TF_TH_TC
        const float4 b0 = WRITE_RINV ? ld_evict_256_f4(brf + k * RS + (long long)r * D + d0, pol_evict)
                                     : ld_cs_f4(brf + k * RS + (long long)r * D + d0);
        const float4 b1 = WRITE_RINV ? ld_evict_256_f4(brf + k * RS + (long long)r * D + d0 + 4, pol_evict)
                                     : ld_cs_f4(brf + k * RS + (long long)r * D + d0 + 4);
#else
        const float4 b0 = *reinterpret_cast<const float4*>(brf + k * RS + (long long)r * D + d0);
        const float4 b1 = *reinterpret_cast<const float4*>(brf + k * RS + (long long)r * D + d0 + 4);
#endif
        br[0] = __fadd_rn(br[0], b0.x); br[1] = __fadd_rn(br[1], b0.y);
        br[2] = __fadd_rn(br[2], b0.z); br[3] = __fadd_rn(br[3], b0.w);
        br[4] = __fadd_rn(br[4], b1.x); br[5] = __fadd_rn(br[5], b1.y);
        br[6] = __fadd_rn(br[6], b1.z); br[7] = __fadd_rn(br[7], b1.w);
      }
      if (ZERO) {
#pragma unroll
        for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
      }
    }
  } else if constexpr (Y16 && WRITE_RINV) {
    // Pattern-E MLP burst: pre-issue ALL 8 Y16 loads + SH load (L2::evict_first) + ALL 4 H loads (L2::evict_last) before first FMA!
    // Collapses sequential DRAM round-trips into one overlapped wave (0 spills, exact Mode-2 FMA order).
    (void)TOPK;
    const __nv_bfloat16* y16_base =
        reinterpret_cast<const __nv_bfloat16*>(Y) + (long long)r * SLOTS * 2 * D + D + d0;
    uint4 yv[TOPK_D8];
#pragma unroll
    for (int k = 0; k < TOPK_D8; ++k) {
#if TF_TH_TC
      yv[k] = ld_evict_256_v4(y16_base + (long long)k * 2 * D, pol_evict);
#else
      yv[k] = *reinterpret_cast<const uint4*>(y16_base + (long long)k * 2 * D);
#endif
    }
    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if constexpr (SH_BF16) {
#if TF_TH_TC
      sv = ld_evict_256_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0, pol_evict);
#else
      sv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
#endif
    } else {
      const float* sh_src = BR != nullptr ? (reinterpret_cast<const float*>(BR) + (long long)r * D + d0)
                                          : (Y + ((long long)r * SLOTS + TOPK_D8) * D + d0);
#if TF_TH_TC
      s0 = ld_evict_256_f4(sh_src, pol_evict);
      s1 = ld_evict_256_f4(sh_src + 4, pol_evict);
#else
      s0 = *reinterpret_cast<const float4*>(sh_src);
      s1 = *reinterpret_cast<const float4*>(sh_src + 4);
#endif
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
#if TF_TH_TC
      hs[s] = ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
      hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
    }
#pragma unroll
    for (int e = 0; e < 8; ++e) br[e] = 0.0f;
#pragma unroll
    for (int k = 0; k < TOPK_D8; ++k) {
      const float wt = __ldg(WTS + (long long)r * SLOTS + k);
      br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
      br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
      br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
      br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
    }
    const float wt8 = __ldg(WTS + (long long)r * SLOTS + TOPK_D8);
    if constexpr (SH_BF16) {
      br[0] = __fmaf_rn(lo(sv.x), wt8, br[0]); br[1] = __fmaf_rn(hi(sv.x), wt8, br[1]);
      br[2] = __fmaf_rn(lo(sv.y), wt8, br[2]); br[3] = __fmaf_rn(hi(sv.y), wt8, br[3]);
      br[4] = __fmaf_rn(lo(sv.z), wt8, br[4]); br[5] = __fmaf_rn(hi(sv.z), wt8, br[5]);
      br[6] = __fmaf_rn(lo(sv.w), wt8, br[6]); br[7] = __fmaf_rn(hi(sv.w), wt8, br[7]);
    } else {
      br[0] = __fmaf_rn(s0.x, wt8, br[0]); br[1] = __fmaf_rn(s0.y, wt8, br[1]);
      br[2] = __fmaf_rn(s0.z, wt8, br[2]); br[3] = __fmaf_rn(s0.w, wt8, br[3]);
      br[4] = __fmaf_rn(s1.x, wt8, br[4]); br[5] = __fmaf_rn(s1.y, wt8, br[5]);
      br[6] = __fmaf_rn(s1.z, wt8, br[6]); br[7] = __fmaf_rn(s1.w, wt8, br[7]);
    }
  } else {
#pragma unroll
    for (int e = 0; e < 8; ++e) br[e] = 0.0f;
    for (int k = 0; k < TOPK; ++k) {
      const long long at = (long long)r * SLOTS + k;
      const float wt = __ldg(WTS + at);
      if constexpr (Y16) {
#if TF_TH_TC
        const uint4 yv = ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
#else
        const uint4 yv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
#endif
        br[0] = __fmaf_rn(lo(yv.x), wt, br[0]); br[1] = __fmaf_rn(hi(yv.x), wt, br[1]);
        br[2] = __fmaf_rn(lo(yv.y), wt, br[2]); br[3] = __fmaf_rn(hi(yv.y), wt, br[3]);
        br[4] = __fmaf_rn(lo(yv.z), wt, br[4]); br[5] = __fmaf_rn(hi(yv.z), wt, br[5]);
        br[6] = __fmaf_rn(lo(yv.w), wt, br[6]); br[7] = __fmaf_rn(hi(yv.w), wt, br[7]);
      } else {
#if TF_TH_TC
        const float4 y0 = ld_cs_f4(Y + at * D + d0);
        const float4 y1 = ld_cs_f4(Y + at * D + d0 + 4);
#else
        const float4 y0 = *reinterpret_cast<const float4*>(Y + at * D + d0);
        const float4 y1 = *reinterpret_cast<const float4*>(Y + at * D + d0 + 4);
#endif
        br[0] = __fmaf_rn(y0.x, wt, br[0]); br[1] = __fmaf_rn(y0.y, wt, br[1]);
        br[2] = __fmaf_rn(y0.z, wt, br[2]); br[3] = __fmaf_rn(y0.w, wt, br[3]);
        br[4] = __fmaf_rn(y1.x, wt, br[4]); br[5] = __fmaf_rn(y1.y, wt, br[5]);
        br[6] = __fmaf_rn(y1.z, wt, br[6]); br[7] = __fmaf_rn(y1.w, wt, br[7]);
      }
    }
    const long long at = (long long)r * SLOTS + TOPK;
    const float wt = __ldg(WTS + at);
    if constexpr (SH_BF16) {
#if TF_TH_TC
      const uint4 sv = ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
      const uint4 sv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR) + (long long)r * D + d0);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
      br[0] = __fmaf_rn(lo(sv.x), wt, br[0]); br[1] = __fmaf_rn(hi(sv.x), wt, br[1]);
      br[2] = __fmaf_rn(lo(sv.y), wt, br[2]); br[3] = __fmaf_rn(hi(sv.y), wt, br[3]);
      br[4] = __fmaf_rn(lo(sv.z), wt, br[4]); br[5] = __fmaf_rn(hi(sv.z), wt, br[5]);
      br[6] = __fmaf_rn(lo(sv.w), wt, br[6]); br[7] = __fmaf_rn(hi(sv.w), wt, br[7]);
    } else {
      const float* sh_src =
          BR != nullptr ? (reinterpret_cast<const float*>(BR) + (long long)r * D + d0) : (Y + at * D + d0);
#if TF_TH_TC
      const float4 s0 = ld_cs_f4(sh_src);
      const float4 s1 = ld_cs_f4(sh_src + 4);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
      const float4 s0 = *reinterpret_cast<const float4*>(sh_src);
      const float4 s1 = *reinterpret_cast<const float4*>(sh_src + 4);
#pragma unroll
      for (int s = 0; s < S; ++s) hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
      br[0] = __fmaf_rn(s0.x, wt, br[0]); br[1] = __fmaf_rn(s0.y, wt, br[1]);
      br[2] = __fmaf_rn(s0.z, wt, br[2]); br[3] = __fmaf_rn(s0.w, wt, br[3]);
      br[4] = __fmaf_rn(s1.x, wt, br[4]); br[5] = __fmaf_rn(s1.y, wt, br[5]);
      br[6] = __fmaf_rn(s1.z, wt, br[6]); br[7] = __fmaf_rn(s1.w, wt, br[7]);
    }
  }
  if constexpr (!(MODE == 4 && BR_BF16)) {
#if TF_TH_TC
    const uint32_t bp0 = f2bf2(br[0], br[1]), bp1 = f2bf2(br[2], br[3]);
    const uint32_t bp2 = f2bf2(br[4], br[5]), bp3 = f2bf2(br[6], br[7]);
    br[0] = lo(bp0); br[1] = hi(bp0); br[2] = lo(bp1); br[3] = hi(bp1);
    br[4] = lo(bp2); br[5] = hi(bp2); br[6] = lo(bp3); br[7] = hi(bp3);
#else
#pragma unroll
    for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
#endif
  }
  const float inj_r[S] = {lo(iv2.x), hi(iv2.x), lo(iv2.y), hi(iv2.y)};
  float pss_s[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float iv = inj_r[s];
    float hv[8], ss[8];
#if TF_TH_TC
    const uint4 packed = make_uint4(
        f2bf2(__fmaf_rn(br[0], iv, lo(hs[s].x)), __fmaf_rn(br[1], iv, hi(hs[s].x))),
        f2bf2(__fmaf_rn(br[2], iv, lo(hs[s].y)), __fmaf_rn(br[3], iv, hi(hs[s].y))),
        f2bf2(__fmaf_rn(br[4], iv, lo(hs[s].z)), __fmaf_rn(br[5], iv, hi(hs[s].z))),
        f2bf2(__fmaf_rn(br[6], iv, lo(hs[s].w)), __fmaf_rn(br[7], iv, hi(hs[s].w))));
    st_l2_hint_v4(HOUT + at0 + (long long)s * D, packed, pol_keep);
    if constexpr (WRITE_MX8) hs[s] = packed;
    hv[0] = lo(packed.x); hv[1] = hi(packed.x); hv[2] = lo(packed.y); hv[3] = hi(packed.y);
    hv[4] = lo(packed.z); hv[5] = hi(packed.z); hv[6] = lo(packed.w); hv[7] = hi(packed.w);
#else
    hv[0] = rbf(__fmaf_rn(br[0], iv, lo(hs[s].x))); hv[1] = rbf(__fmaf_rn(br[1], iv, hi(hs[s].x)));
    hv[2] = rbf(__fmaf_rn(br[2], iv, lo(hs[s].y))); hv[3] = rbf(__fmaf_rn(br[3], iv, hi(hs[s].y)));
    hv[4] = rbf(__fmaf_rn(br[4], iv, lo(hs[s].z))); hv[5] = rbf(__fmaf_rn(br[5], iv, hi(hs[s].z)));
    hv[6] = rbf(__fmaf_rn(br[6], iv, lo(hs[s].w))); hv[7] = rbf(__fmaf_rn(br[7], iv, hi(hs[s].w)));
    const uint4 packed = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
    *reinterpret_cast<uint4*>(HOUT + at0 + (long long)s * D) = packed;
    if constexpr (WRITE_MX8) hs[s] = packed;
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
    pss_s[s] = slice_sum_vec8(ss);
  }
  if constexpr (WRITE_MX8) {
    emit_rinv_and_mx8_from_smem(RINV, SCALE, H_MX8, H_SF, hs[0], hs[1], hs[2], hs[3], r, c, lane, at0, d0, pss_s, eps,
                                pol_keep);
  } else if constexpr (WRITE_RINV) {
    emit_rinv_from_smem(RINV, r, c, lane, pss_s, eps, pol_keep);
  } else {
    if (lane == 0) {
      *reinterpret_cast<float4*>(PSS + ((long long)r * NC + c) * S) =
          make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
    }
  }
}

// V16.3 L3b: Split-Wave <= 48-reg (6 CTAs/SM = 100% SM occupancy, 0 B spills!) MoE16+SHBF16 Direct-RINV writeback.
// Splits the 8 routed Y16 expert loads into two 4-expert waves (k=0..3, then k=4..7 + SH) and defers H[0..3] burst loads
// until Y/WTS/SH are dead so peak live registers stay <= 40 regs with ZERO local-memory spills while preserving the EXACT
// IEEE FP32 accumulation order (k = 0..7, then SH -> f2bf2 -> H update -> slice_sum_vec8 -> emit_rinv_from_smem, 0 bit diffs!).
template <bool WRITE_MX8 = false, bool DISCARD_L2 = false>
__device__ __forceinline__ void wb_moe16_shbf16_rinv_v163_impl(
    const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
    const float* __restrict__ Y, const float* __restrict__ WTS, int TOPK, int SLOTS,
    const __nv_bfloat16* __restrict__ SH, float eps, const float* __restrict__ SCALE = nullptr,
    uint8_t* __restrict__ H_MX8 = nullptr, uint8_t* __restrict__ H_SF = nullptr, int M_ROWS = 0) {
  (void)TOPK;
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
#if TF_TH_TC
  const uint64_t pol_evict = evict_first();
#endif
  if constexpr (WRITE_MX8) {
    if (r >= M_ROWS) {
#if TF_TH_TC
      emit_mx8_tail_sf_d8(H_SF, r, c, lane, evict_last());
#else
      emit_mx8_tail_sf_d8(H_SF, r, c, lane, 0ull);
#endif
      return;
    }
  }
  const __nv_bfloat16* const y16_base =
      reinterpret_cast<const __nv_bfloat16*>(Y) + (long long)r * SLOTS * 2 * D + D + d0;
  const float* const wts_r = WTS + (long long)r * SLOTS;

  float br[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  // Wave 0: experts k = 0..3 (4 x 128b L2::evict_first loads in flight, peak ~32 regs).
  {
    uint4 yv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#if TF_TH_TC
      yv[k] = ld_evict_256_v4(y16_base + (long long)k * 2 * D, pol_evict);
#else
      yv[k] = *reinterpret_cast<const uint4*>(y16_base + (long long)k * 2 * D);
#endif
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float wt = __ldg(wts_r + k);
      br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
      br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
      br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
      br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
    }
    if constexpr (DISCARD_L2) {
      __syncwarp();
      if ((lane & 7) == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) v17b_l2_discard_128(y16_base + (long long)k * 2 * D);
      }
    }
  }
  asm volatile("" ::: "memory");

  // Wave 1: experts k = 4..7 (4 x 128b L2::evict_first loads) + BF16 shared expert SH.
  {
    uint4 yv[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
#if TF_TH_TC
      yv[k] = ld_evict_256_v4(y16_base + (long long)(k + 4) * 2 * D, pol_evict);
#else
      yv[k] = *reinterpret_cast<const uint4*>(y16_base + (long long)(k + 4) * 2 * D);
#endif
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float wt = __ldg(wts_r + (k + 4));
      br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
      br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
      br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
      br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
    }
  }
  {
#if TF_TH_TC
    const uint4 sv = ld_evict_256_v4(SH + (long long)r * D + d0, pol_evict);
#else
    const uint4 sv = *reinterpret_cast<const uint4*>(SH + (long long)r * D + d0);
#endif
    const float wt8 = __ldg(wts_r + TOPK_D8);
    br[0] = __fmaf_rn(lo(sv.x), wt8, br[0]); br[1] = __fmaf_rn(hi(sv.x), wt8, br[1]);
    br[2] = __fmaf_rn(lo(sv.y), wt8, br[2]); br[3] = __fmaf_rn(hi(sv.y), wt8, br[3]);
    br[4] = __fmaf_rn(lo(sv.z), wt8, br[4]); br[5] = __fmaf_rn(hi(sv.z), wt8, br[5]);
    br[6] = __fmaf_rn(lo(sv.w), wt8, br[6]); br[7] = __fmaf_rn(hi(sv.w), wt8, br[7]);
    if constexpr (DISCARD_L2) {
      __syncwarp();
      if ((lane & 7) == 0) {
#pragma unroll
        for (int k = 4; k < 8; ++k) v17b_l2_discard_128(y16_base + (long long)k * 2 * D);
        v17b_l2_discard_128(SH + (long long)r * D + d0);
      }
    }
  }
  asm volatile("" ::: "memory");

  // Pack rounded branch to 4 BF16x2 regs (halves live branch state from 8 -> 4 regs before H[0..3] burst!).
#if TF_TH_TC
  const uint32_t bp0 = f2bf2(br[0], br[1]), bp1 = f2bf2(br[2], br[3]);
  const uint32_t bp2 = f2bf2(br[4], br[5]), bp3 = f2bf2(br[6], br[7]);
  const uint64_t pol_keep = evict_last();
#else
  const uint32_t bp0 = pack(rbf(br[0]), rbf(br[1])), bp1 = pack(rbf(br[2]), rbf(br[3]));
  const uint32_t bp2 = pack(rbf(br[4]), rbf(br[5])), bp3 = pack(rbf(br[6]), rbf(br[7]));
  const uint64_t pol_keep = 0ull;
#endif

  // Phase 3: H[0..3] burst loads (L2::evict_last) -> HOUT stores + exact slice_sum_vec8 + direct RINV.
  const long long at0 = (long long)r * W + d0;
  uint4 hs[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
#if TF_TH_TC
    hs[s] = ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
    hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
  }
  const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r * S));
  const float inj_r[S] = {lo(iv2.x), hi(iv2.x), lo(iv2.y), hi(iv2.y)};
  float pss_s[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float iv = inj_r[s];
    float hv[8], ss[8];
#if TF_TH_TC
    const uint4 packed = make_uint4(
        f2bf2(__fmaf_rn(lo(bp0), iv, lo(hs[s].x)), __fmaf_rn(hi(bp0), iv, hi(hs[s].x))),
        f2bf2(__fmaf_rn(lo(bp1), iv, lo(hs[s].y)), __fmaf_rn(hi(bp1), iv, hi(hs[s].y))),
        f2bf2(__fmaf_rn(lo(bp2), iv, lo(hs[s].z)), __fmaf_rn(hi(bp2), iv, hi(hs[s].z))),
        f2bf2(__fmaf_rn(lo(bp3), iv, lo(hs[s].w)), __fmaf_rn(hi(bp3), iv, hi(hs[s].w))));
    st_l2_hint_v4(HOUT + at0 + (long long)s * D, packed, pol_keep);
    if constexpr (WRITE_MX8) hs[s] = packed;
    hv[0] = lo(packed.x); hv[1] = hi(packed.x); hv[2] = lo(packed.y); hv[3] = hi(packed.y);
    hv[4] = lo(packed.z); hv[5] = hi(packed.z); hv[6] = lo(packed.w); hv[7] = hi(packed.w);
#else
    hv[0] = rbf(__fmaf_rn(lo(bp0), iv, lo(hs[s].x))); hv[1] = rbf(__fmaf_rn(hi(bp0), iv, hi(hs[s].x)));
    hv[2] = rbf(__fmaf_rn(lo(bp1), iv, lo(hs[s].y))); hv[3] = rbf(__fmaf_rn(hi(bp1), iv, hi(hs[s].y)));
    hv[4] = rbf(__fmaf_rn(lo(bp2), iv, lo(hs[s].z))); hv[5] = rbf(__fmaf_rn(hi(bp2), iv, hi(hs[s].z)));
    hv[6] = rbf(__fmaf_rn(lo(bp3), iv, lo(hs[s].w))); hv[7] = rbf(__fmaf_rn(hi(bp3), iv, hi(hs[s].w)));
    const uint4 packed = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
    *reinterpret_cast<uint4*>(HOUT + at0 + (long long)s * D) = packed;
    if constexpr (WRITE_MX8) hs[s] = packed;
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
    pss_s[s] = slice_sum_vec8(ss);
  }
  if constexpr (WRITE_MX8) {
    emit_rinv_and_mx8_from_smem(RINV, SCALE, H_MX8, H_SF, hs[0], hs[1], hs[2], hs[3], r, c, lane, at0, d0, pss_s, eps,
                                pol_keep);
  } else {
    emit_rinv_from_smem(RINV, r, c, lane, pss_s, eps, pol_keep);
  }
}

// Fused MoE-sum writeback (pairs with Track I5-A / M2 down_w4a4_sum_dyn eliminating 86 GB y16 bounce!):
// Streams pre-summed routed moe_f32 [M, 2048] (ld_cs_f4) + optional shared expert [M, 2048] (ld_cs_v4 BF16 or ld_cs_f4 FP32),
// pre-issues ALL 4 streams of H via L2::evict_last in one burst before FMAs, applies exact single Mode-2 BF16 rounding
// br[e] = rbf(fma(sh[e], sh_wt, moe_f32[e])), updates H with L2::evict_last (keeping H_strip hot in L2 for down_mx8 -> upmix_d8!),
// and writes either exact PSS[row] (WRITE_RINV=false), exact RINV[row] (WRITE_RINV=true), or RINV + direct MXFP8 (WRITE_MX8=true).
template <bool SH_BF16, bool WRITE_RINV = false, bool WRITE_MX8 = false, bool MOE_BF16 = false, bool DISCARD_L2 = false>
__device__ __forceinline__ void wb_moe_sum_impl(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* __restrict__ PSS,
                                                float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
                                                const void* __restrict__ MOE_IN, const float* __restrict__ WTS,
                                                int SLOTS, const void* __restrict__ SH, float eps,
                                                const float* __restrict__ SCALE = nullptr,
                                                uint8_t* __restrict__ H_MX8 = nullptr,
                                                uint8_t* __restrict__ H_SF = nullptr, int M_ROWS = 0) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
  const long long at0 = (long long)r * W + d0;
  const long long rd0 = (long long)r * D + d0;
#if TF_TH_TC
  const uint64_t pol_keep = evict_last();
  const uint64_t pol_evict = WRITE_RINV ? evict_first() : 0ull;
#else
  const uint64_t pol_keep = 0ull;
  const uint64_t pol_evict = 0ull;
#endif
  if constexpr (WRITE_MX8) {
    if (r >= M_ROWS) {
      emit_mx8_tail_sf_d8(H_SF, r, c, lane, pol_keep);
      return;
    }
  }
  uint4 mv_bf16 = make_uint4(0u, 0u, 0u, 0u);
  float4 m0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if constexpr (MOE_BF16) {
    const __nv_bfloat16* const mp = reinterpret_cast<const __nv_bfloat16*>(MOE_IN) + rd0;
#if TF_TH_TC
    mv_bf16 = WRITE_RINV ? ld_evict_256_v4(mp, pol_evict) : ld_cs_v4(mp);
#else
    mv_bf16 = *reinterpret_cast<const uint4*>(mp);
#endif
  } else {
    const float* const mp = reinterpret_cast<const float*>(MOE_IN) + rd0;
#if TF_TH_TC
    m0 = WRITE_RINV ? ld_evict_256_f4(mp, pol_evict) : ld_cs_f4(mp);
    m1 = WRITE_RINV ? ld_evict_256_f4(mp + 4, pol_evict) : ld_cs_f4(mp + 4);
#else
    m0 = *reinterpret_cast<const float4*>(mp);
    m1 = *reinterpret_cast<const float4*>(mp + 4);
#endif
  }
  float sh_wt = 0.0f;
  uint4 sv_bf16 = make_uint4(0u, 0u, 0u, 0u);
  float4 s0_f32 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  float4 s1_f32 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (SH != nullptr) {
    sh_wt = __ldg(WTS + (long long)r * SLOTS + (SLOTS - 1));
    if constexpr (SH_BF16) {
#if TF_TH_TC
      sv_bf16 = WRITE_RINV ? ld_evict_256_v4(reinterpret_cast<const __nv_bfloat16*>(SH) + rd0, pol_evict)
                           : ld_cs_v4(reinterpret_cast<const __nv_bfloat16*>(SH) + rd0);
#else
      sv_bf16 = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(SH) + rd0);
#endif
    } else {
      const float* shp = reinterpret_cast<const float*>(SH) + rd0;
#if TF_TH_TC
      s0_f32 = WRITE_RINV ? ld_evict_256_f4(shp, pol_evict) : ld_cs_f4(shp);
      s1_f32 = WRITE_RINV ? ld_evict_256_f4(shp + 4, pol_evict) : ld_cs_f4(shp + 4);
#else
      s0_f32 = *reinterpret_cast<const float4*>(shp);
      s1_f32 = *reinterpret_cast<const float4*>(shp + 4);
#endif
    }
  }
  const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r * S));
  uint4 hs[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
#if TF_TH_TC
    hs[s] = WRITE_RINV ? ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep)
                       : ld_l2_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
    hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
  }

  float br[8];
  if constexpr (MOE_BF16) {
    br[0] = lo(mv_bf16.x); br[1] = hi(mv_bf16.x);
    br[2] = lo(mv_bf16.y); br[3] = hi(mv_bf16.y);
    br[4] = lo(mv_bf16.z); br[5] = hi(mv_bf16.z);
    br[6] = lo(mv_bf16.w); br[7] = hi(mv_bf16.w);
  } else {
    br[0] = m0.x; br[1] = m0.y; br[2] = m0.z; br[3] = m0.w;
    br[4] = m1.x; br[5] = m1.y; br[6] = m1.z; br[7] = m1.w;
  }
  if (SH != nullptr) {
    if constexpr (SH_BF16) {
      br[0] = __fmaf_rn(lo(sv_bf16.x), sh_wt, br[0]); br[1] = __fmaf_rn(hi(sv_bf16.x), sh_wt, br[1]);
      br[2] = __fmaf_rn(lo(sv_bf16.y), sh_wt, br[2]); br[3] = __fmaf_rn(hi(sv_bf16.y), sh_wt, br[3]);
      br[4] = __fmaf_rn(lo(sv_bf16.z), sh_wt, br[4]); br[5] = __fmaf_rn(hi(sv_bf16.z), sh_wt, br[5]);
      br[6] = __fmaf_rn(lo(sv_bf16.w), sh_wt, br[6]); br[7] = __fmaf_rn(hi(sv_bf16.w), sh_wt, br[7]);
    } else {
      br[0] = __fmaf_rn(s0_f32.x, sh_wt, br[0]); br[1] = __fmaf_rn(s0_f32.y, sh_wt, br[1]);
      br[2] = __fmaf_rn(s0_f32.z, sh_wt, br[2]); br[3] = __fmaf_rn(s0_f32.w, sh_wt, br[3]);
      br[4] = __fmaf_rn(s1_f32.x, sh_wt, br[4]); br[5] = __fmaf_rn(s1_f32.y, sh_wt, br[5]);
      br[6] = __fmaf_rn(s1_f32.z, sh_wt, br[6]); br[7] = __fmaf_rn(s1_f32.w, sh_wt, br[7]);
    }
  }
  if constexpr (DISCARD_L2) {
    __syncwarp();
    if constexpr (MOE_BF16) {
      if ((lane & 7) == 0) v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(MOE_IN) + rd0);
    } else {
      if ((lane & 3) == 0) v17b_l2_discard_128(reinterpret_cast<const float*>(MOE_IN) + rd0);
    }
    if (SH != nullptr) {
      if constexpr (SH_BF16) {
        if ((lane & 7) == 0) v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(SH) + rd0);
      } else {
        if ((lane & 3) == 0) v17b_l2_discard_128(reinterpret_cast<const float*>(SH) + rd0);
      }
    }
  }
#if TF_TH_TC
  {
    const uint32_t bp0 = f2bf2(br[0], br[1]), bp1 = f2bf2(br[2], br[3]);
    const uint32_t bp2 = f2bf2(br[4], br[5]), bp3 = f2bf2(br[6], br[7]);
    br[0] = lo(bp0); br[1] = hi(bp0); br[2] = lo(bp1); br[3] = hi(bp1);
    br[4] = lo(bp2); br[5] = hi(bp2); br[6] = lo(bp3); br[7] = hi(bp3);
  }
#else
#pragma unroll
  for (int e = 0; e < 8; ++e) br[e] = rbf(br[e]);
#endif

  const float inj_r[S] = {lo(iv2.x), hi(iv2.x), lo(iv2.y), hi(iv2.y)};
  float pss_s[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float iv = inj_r[s];
    float hv[8], ss[8];
#if TF_TH_TC
    const uint4 packed = make_uint4(
        f2bf2(__fmaf_rn(br[0], iv, lo(hs[s].x)), __fmaf_rn(br[1], iv, hi(hs[s].x))),
        f2bf2(__fmaf_rn(br[2], iv, lo(hs[s].y)), __fmaf_rn(br[3], iv, hi(hs[s].y))),
        f2bf2(__fmaf_rn(br[4], iv, lo(hs[s].z)), __fmaf_rn(br[5], iv, hi(hs[s].z))),
        f2bf2(__fmaf_rn(br[6], iv, lo(hs[s].w)), __fmaf_rn(br[7], iv, hi(hs[s].w))));
    st_l2_hint_v4(HOUT + at0 + (long long)s * D, packed, pol_keep);
    if constexpr (WRITE_MX8) hs[s] = packed;
    hv[0] = lo(packed.x); hv[1] = hi(packed.x); hv[2] = lo(packed.y); hv[3] = hi(packed.y);
    hv[4] = lo(packed.z); hv[5] = hi(packed.z); hv[6] = lo(packed.w); hv[7] = hi(packed.w);
#else
    hv[0] = rbf(__fmaf_rn(br[0], iv, lo(hs[s].x))); hv[1] = rbf(__fmaf_rn(br[1], iv, hi(hs[s].x)));
    hv[2] = rbf(__fmaf_rn(br[2], iv, lo(hs[s].y))); hv[3] = rbf(__fmaf_rn(br[3], iv, hi(hs[s].y)));
    hv[4] = rbf(__fmaf_rn(br[4], iv, lo(hs[s].z))); hv[5] = rbf(__fmaf_rn(br[5], iv, hi(hs[s].z)));
    hv[6] = rbf(__fmaf_rn(br[6], iv, lo(hs[s].w))); hv[7] = rbf(__fmaf_rn(br[7], iv, hi(hs[s].w)));
    const uint4 packed = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
    *reinterpret_cast<uint4*>(HOUT + at0 + (long long)s * D) = packed;
    if constexpr (WRITE_MX8) hs[s] = packed;
#endif
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
    pss_s[s] = slice_sum_vec8(ss);
  }
  if constexpr (WRITE_MX8) {
    emit_rinv_and_mx8_from_smem(RINV, SCALE, H_MX8, H_SF, hs[0], hs[1], hs[2], hs[3], r, c, lane, at0, d0, pss_s, eps,
                                pol_keep);
  } else if constexpr (WRITE_RINV) {
    emit_rinv_from_smem(RINV, r, c, lane, pss_s, eps, pol_keep);
  } else {
    if (lane == 0) {
      *reinterpret_cast<float4*>(PSS + ((long long)r * NC + c) * S) =
          make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
    }
  }
}

__device__ __forceinline__ void sh16_scatter_impl(const __nv_bfloat16* __restrict__ SH, float* __restrict__ Y,
                                                  int SLOTS) {
  const int r = blockIdx.x, d0 = threadIdx.x * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(SH + (long long)r * D + d0);
  const long long dst = ((long long)r * SLOTS + (SLOTS - 1)) * D + d0;
  *reinterpret_cast<float4*>(Y + dst) = make_float4(lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y));
  *reinterpret_cast<float4*>(Y + dst + 4) = make_float4(lo(raw.z), hi(raw.z), lo(raw.w), hi(raw.w));
}

__device__ __forceinline__ void y16_widen_impl(float* Y, int SLOTS) {
  const long long at = (long long)blockIdx.x * SLOTS + blockIdx.y;
  const int d0 = threadIdx.x * 8;
  const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(Y) + at * 2 * D + D + d0);
  const float4 f0 = make_float4(lo(raw.x), hi(raw.x), lo(raw.y), hi(raw.y));
  const float4 f1 = make_float4(lo(raw.z), hi(raw.z), lo(raw.w), hi(raw.w));
  __syncthreads();
  *reinterpret_cast<float4*>(Y + at * D + d0) = f0;
  *reinterpret_cast<float4*>(Y + at * D + d0 + 4) = f1;
}

}  // namespace th_d8

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_bf16(const uint32_t* __restrict__ P, uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_bf16_impl(P, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_mx8(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                           uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_mx8_impl(CODES, SCALES, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_rht4(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                            const float* __restrict__ ROW_SCALES, uint4* __restrict__ OUT, int up, int n_rows) {
  th_d8::tile_rht4_impl(CODES, SCALES, ROW_SCALES, OUT, up, n_rows);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS, const float* __restrict__ SCALE,
                       const uint4* __restrict__ WT, uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ,
                       float4* __restrict__ RINV, int M, float eps, int N, const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_impl(H, PSS, SCALE, WT, ACT, INJ, RINV, M, eps, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8_s2(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                          const float* __restrict__ SCALE, const uint4* __restrict__ WT, uint4* __restrict__ ACT,
                          __nv_bfloat16* __restrict__ INJ, float4* __restrict__ RINV, int M, float eps, int N,
                          const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_s2_impl(H, PSS, SCALE, WT, ACT, INJ, RINV, M, eps, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_mx8_fp8(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                               uint8_t* __restrict__ OUT, int n_rows) {
  th_d8::tile_down_mx8_fp8_impl(CODES, SCALES, OUT, n_rows);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_tile_d8_rht4_fp8(const uint8_t* __restrict__ CODES, const uint8_t* __restrict__ SCALES,
                                const float* __restrict__ ROW_SCALES, uint8_t* __restrict__ OUT, int n_rows) {
  th_d8::tile_down_rht4_fp8_impl(CODES, SCALES, ROW_SCALES, OUT, n_rows);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8_mx8(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                           const float* __restrict__ SCALE, const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                           __nv_bfloat16* __restrict__ INJ, float4* __restrict__ RINV, int M, float eps, int N,
                           const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_mx8_impl<false>(H, PSS, SCALE, WT, ACT, INJ, nullptr, RINV, M, eps, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8_mx8_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_mx8_impl<true>(H, nullptr, SCALE, WT, ACT, INJ, RINV, nullptr, M, 0.0f, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::D_THREADS, 1)
    tf_thor_hc_down_d8_mx8_1c(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                              const float* __restrict__ SCALE, const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                              __nv_bfloat16* __restrict__ INJ, float4* __restrict__ RINV, int M, float eps, int N,
                              const __grid_constant__ CUtensorMap tmh) {
  th_d8::down_mx8_1c_impl(H, PSS, SCALE, WT, ACT, INJ, RINV, M, eps, N, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::M64_THREADS, 1)
    tf_thor_hc_down_d8_mx8_64(const __nv_bfloat16* __restrict__ H, const float* __restrict__ PSS,
                              const float* __restrict__ SCALE, const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                              __nv_bfloat16* __restrict__ INJ, float4* __restrict__ RINV, int M, float eps, int N,
                              const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_impl<false>(H, PSS, SCALE, WT, ACT, INJ, nullptr, RINV, M, eps, N, &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::M64_THREADS, 1)
    tf_thor_hc_down_d8_mx8_64_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                   const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                   uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                   const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_impl<true>(H, nullptr, SCALE, WT, ACT, INJ, RINV, nullptr, M, 0.0f, N, &tmh64);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900
#define TF_TH_CLUSTER2
#else
#define TF_TH_CLUSTER2 __cluster_dims__(2, 1, 1)
#endif

extern "C" __global__ TF_TH_CLUSTER2 void __launch_bounds__(th_d8::M64_THREADS, 2)
    tf_thor_hc_down_d8_mx8_64_s2_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                      const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                      uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_s2_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh64);
}

extern "C" __global__ TF_TH_CLUSTER2 void __launch_bounds__(th_d8::M64_THREADS, 2)
    tf_thor_hc_down_d8_mx8_64_s4_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                      const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                      uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_s4_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh64);
}

extern "C" __global__ TF_TH_CLUSTER2 void __launch_bounds__(th_d8::M32_THREADS, 2)
    tf_thor_hc_down_d8_mx8_32_s2_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                      const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                      uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh32) {
  th_d8::down_mx8_32_s2_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh32);
}

extern "C" __global__ void __launch_bounds__(th_d8::F32_THREADS, 1)
    tf_thor_hc_down_d8_mx8_32_1c_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                      const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                      uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh32) {
  th_d8::down_mx8_32_1c_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh32);
}

extern "C" __global__ void __launch_bounds__(th_d8::F64_THREADS, 1)
    tf_thor_hc_down_d8_mx8_64_1c_rinv(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                      const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                      uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_1c_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                        const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                        __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                        const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_impl(ACT, WT, RINV, SCALE, MIXED, XSM, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                            const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                            __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                            const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<0, true>(ACT, WT, RINV, SCALE, MIXED, XSM, nullptr, nullptr, 0.0f, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_rht4(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                 const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                 uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs, int M,
                                 const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<1, false>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, act_gs, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_rht4(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                      const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                      __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                      uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, float act_gs, int M,
                                      const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<1, true>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_mx8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, int M,
                                const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<2, false>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, 0.0f, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_mx8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                     const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                     __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                     uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF, int M,
                                     const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<2, true>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, 0.0f, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::WD_THREADS, 1)
    tf_thor_hc_wb_down64_mode0_mx8_d8(__nv_bfloat16* H, const float* __restrict__ SCALE,
                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                      __nv_bfloat16* INJ_OUT, float4* __restrict__ RINV, int M, float eps, int N,
                                      const __grid_constant__ CUtensorMap tmh64) {
  th_d8::wb_down_64_mx8_impl<0, false, false>(H, SCALE, WT, ACT, nullptr, INJ_OUT, RINV, nullptr, nullptr, nullptr, 0,
                                              1, 0, M, eps, N, &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::WD_THREADS, 1)
    tf_thor_hc_wb_down64_slices_mx8_d8(__nv_bfloat16* H, const float* __restrict__ SCALE,
                                       const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                       const __nv_bfloat16* INJ_IN, __nv_bfloat16* INJ_OUT, float4* __restrict__ RINV,
                                       const float* __restrict__ BR, long long RS, int WORLD, int ZERO, int M,
                                       float eps, int N, const __grid_constant__ CUtensorMap tmh64) {
  th_d8::wb_down_64_mx8_impl<4, false, false>(H, SCALE, WT, ACT, INJ_IN, INJ_OUT, RINV, BR, nullptr, nullptr, RS,
                                              WORLD, ZERO, M, eps, N, &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::WD_THREADS, 1)
    tf_thor_hc_wb_down64_slices_bf16_mx8_d8(__nv_bfloat16* H, const float* __restrict__ SCALE,
                                            const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                            const __nv_bfloat16* INJ_IN, __nv_bfloat16* INJ_OUT,
                                            float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ BR,
                                            long long RS, int WORLD, int ZERO, int M, float eps, int N,
                                            const __grid_constant__ CUtensorMap tmh64) {
  th_d8::wb_down_64_mx8_impl<4, true, false>(H, SCALE, WT, ACT, INJ_IN, INJ_OUT, RINV, BR, nullptr, nullptr, RS, WORLD,
                                             ZERO, M, eps, N, &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::WD_THREADS, 1)
    tf_thor_hc_wb_down64_moe16_mx8_d8(__nv_bfloat16* H, const float* __restrict__ SCALE,
                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                      const __nv_bfloat16* INJ_IN, __nv_bfloat16* INJ_OUT, float4* __restrict__ RINV,
                                      const float* __restrict__ SH, const float* __restrict__ Y,
                                      const float* __restrict__ WTS, int M, float eps, int N,
                                      const __grid_constant__ CUtensorMap tmh64) {
  th_d8::wb_down_64_mx8_impl<2, false, false>(H, SCALE, WT, ACT, INJ_IN, INJ_OUT, RINV, SH, Y, WTS, 0, 1, 0, M, eps, N,
                                              &tmh64);
}

extern "C" __global__ void __launch_bounds__(th_d8::WD_THREADS, 1)
    tf_thor_hc_wb_down64_moe16_shbf16_mx8_d8(__nv_bfloat16* H, const float* __restrict__ SCALE,
                                             const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                             const __nv_bfloat16* INJ_IN, __nv_bfloat16* INJ_OUT,
                                             float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ SH,
                                             const float* __restrict__ Y, const float* __restrict__ WTS, int M,
                                             float eps, int N, const __grid_constant__ CUtensorMap tmh64) {
  th_d8::wb_down_64_mx8_impl<2, false, true>(H, SCALE, WT, ACT, INJ_IN, INJ_OUT, RINV, SH, Y, WTS, 0, 1, 0, M, eps, N,
                                             &tmh64);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_mode0_d8(const __nv_bfloat16* H, float* PSS) {
  th_d8::wb_vec_impl<0, false, false, false, false>(H, nullptr, PSS, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1,
                                                    0, 1, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_slices_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const float* BR,
                            const __nv_bfloat16* INJ, long long RS, int WORLD, int ZERO) {
  th_d8::wb_vec_impl<4, false, false, false, false>(H, HOUT, PSS, nullptr, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1,
                                                    ZERO, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_slices_bf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* BR,
                                 const __nv_bfloat16* INJ, long long RS, int WORLD, int ZERO) {
  th_d8::wb_vec_impl<4, false, true, false, false>(H, HOUT, PSS, nullptr, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1,
                                                   ZERO, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_sum_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                             const float* MOE_F32, const float* WTS, int SLOTS, const float* SH) {
  th_d8::wb_moe_sum_impl<false, false>(H, HOUT, PSS, nullptr, INJ, MOE_F32, WTS, SLOTS, SH, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_sum_shbf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                                    const float* MOE_F32, const float* WTS, int SLOTS, const __nv_bfloat16* SH) {
  th_d8::wb_moe_sum_impl<true, false>(H, HOUT, PSS, nullptr, INJ, MOE_F32, WTS, SLOTS, SH, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                         const float* Y, const float* WTS, int TOPK, int SLOTS, const float* SH) {
  th_d8::wb_vec_impl<2, false, false, false, false>(H, HOUT, PSS, nullptr, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_shbf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                                const float* Y, const float* WTS, int TOPK, int SLOTS, const __nv_bfloat16* SH) {
  th_d8::wb_vec_impl<2, false, false, true, false>(H, HOUT, PSS, nullptr, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                           const float* Y, const float* WTS, int TOPK, int SLOTS, const float* SH) {
  th_d8::wb_vec_impl<2, true, false, false, false>(H, HOUT, PSS, nullptr, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe16_shbf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                                  const float* Y, const float* WTS, int TOPK, int SLOTS, const __nv_bfloat16* SH) {
  th_d8::wb_vec_impl<2, true, false, true, false>(H, HOUT, PSS, nullptr, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, 0.0f);
}

// ---- M1 Direct-RINV Writeback Kernels (128 B static SMEM, 0 TMEM, 0 PSS, L2::256B evict_first/evict_last) ----

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_mode0_rinv_d8(const __nv_bfloat16* H, float4* __restrict__ RINV, float eps) {
  th_d8::wb_vec_impl<0, false, false, false, true>(H, nullptr, nullptr, RINV, nullptr, nullptr, nullptr, nullptr, 0, 1,
                                                   0, 1, 0, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                 const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ, long long RS,
                                 int WORLD, int ZERO, float eps) {
  th_d8::wb_vec_impl<4, false, false, false, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1,
                                                   ZERO, eps);
}

extern "C" __global__ void __launch_bounds__(256, 5)
    tf_thor_hc_wb_slices_bf16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                      const __nv_bfloat16* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                      long long RS, int WORLD, int ZERO, float eps) {
  th_d8::wb_vec_impl<4, false, true, false, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS, WORLD, 0, 1,
                                                  ZERO, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                const float* __restrict__ WTS, int TOPK, int SLOTS, const float* __restrict__ SH,
                                float eps) {
  th_d8::wb_vec_impl<2, true, false, false, true>(H, HOUT, nullptr, RINV, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                       const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                       const float* __restrict__ WTS, int TOPK, int SLOTS,
                                       const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_vec_impl<2, true, false, true, true>(H, HOUT, nullptr, RINV, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe16_shbf16_rinv_v163(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                         const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                         const float* __restrict__ WTS, int TOPK, int SLOTS,
                                         const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_moe16_shbf16_rinv_v163_impl(H, HOUT, RINV, INJ, Y, WTS, TOPK, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                  const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                  const float* __restrict__ WTS, int SLOTS, const float* __restrict__ SH, float eps) {
  th_d8::wb_moe_sum_impl<false, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_shbf16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                         const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                         const float* __restrict__ WTS, int SLOTS, const __nv_bfloat16* __restrict__ SH,
                                         float eps) {
  th_d8::wb_moe_sum_impl<true, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256) tf_thor_hc_y16_widen_d8(float* Y, int SLOTS) {
  th_d8::y16_widen_impl(Y, SLOTS);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_sh16_scatter_d8(const __nv_bfloat16* SH, float* Y, int SLOTS) {
  th_d8::sh16_scatter_impl(SH, Y, SLOTS);
}

// ---- V15-P2b Direct-MXFP8 Emit in WB + Zero-Normalizer 2-CTA Cluster Down (0 bit diffs vs 64_s4_rinv!) ----

extern "C" __global__ TF_TH_CLUSTER2 void __launch_bounds__(th_d8::F8_THREADS, 2)
    tf_thor_hc_down_d8_from_mx8_s4(const uint8_t* __restrict__ H_SF, const uint8_t* __restrict__ WT,
                                   uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                   const __grid_constant__ CUtensorMap tmh_mx8) {
  th_d8::down_from_mx8_s4_impl(H_SF, WT, ACT, INJ, M, N, &tmh_mx8);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_mode0_rinv_mx8_d8(const __nv_bfloat16* H, float4* __restrict__ RINV, float eps,
                                    const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                    uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<0, false, false, false, true, true>(H, nullptr, nullptr, RINV, nullptr, nullptr, nullptr, nullptr,
                                                         0, 1, 0, 1, 0, eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                     const float* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ, long long RS,
                                     int WORLD, int ZERO, float eps, const float* __restrict__ SCALE,
                                     uint8_t* __restrict__ H_MX8, uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<4, false, false, false, true, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS, WORLD,
                                                         0, 1, ZERO, eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_bf16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                          const __nv_bfloat16* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                          long long RS, int WORLD, int ZERO, float eps, const float* __restrict__ SCALE,
                                          uint8_t* __restrict__ H_MX8, uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<4, false, true, false, true, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS, WORLD, 0,
                                                        1, ZERO, eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                    const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                    const float* __restrict__ WTS, int TOPK, int SLOTS, const float* __restrict__ SH,
                                    float eps, const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                    uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<2, true, false, false, true, true>(H, HOUT, nullptr, RINV, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0,
                                                        eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                           const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                           const float* __restrict__ WTS, int TOPK, int SLOTS,
                                           const __nv_bfloat16* __restrict__ SH, float eps,
                                           const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                           uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<2, true, false, true, true, true>(H, HOUT, nullptr, RINV, SH, INJ, Y, WTS, 0, 1, TOPK, SLOTS, 0,
                                                       eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                      const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                      const float* __restrict__ WTS, int SLOTS, const float* __restrict__ SH, float eps,
                                      const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                      uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<false, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps, SCALE, H_MX8,
                                            H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_shbf16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                             const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                             const float* __restrict__ WTS, int SLOTS,
                                             const __nv_bfloat16* __restrict__ SH, float eps,
                                             const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                             uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<true, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps, SCALE, H_MX8,
                                           H_SF, M_ROWS);
}

// ---- V15.1 BF16 MoE-Sum Writeback Kernels (133.5 MB BF16 moe_sum @ 32K = 8x smaller than y16, 2x smaller than FP32) ----

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_sum_bf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS, const __nv_bfloat16* INJ,
                                  const __nv_bfloat16* MOE_BF16, const float* WTS, int SLOTS, const float* SH) {
  th_d8::wb_moe_sum_impl<false, false, false, true>(H, HOUT, PSS, nullptr, INJ, MOE_BF16, WTS, SLOTS, SH, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float* PSS,
                                         const __nv_bfloat16* INJ, const __nv_bfloat16* MOE_BF16, const float* WTS,
                                         int SLOTS, const __nv_bfloat16* SH) {
  th_d8::wb_moe_sum_impl<true, false, false, true>(H, HOUT, PSS, nullptr, INJ, MOE_BF16, WTS, SLOTS, SH, 0.0f);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_bf16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                       const __nv_bfloat16* __restrict__ INJ, const __nv_bfloat16* __restrict__ MOE_BF16,
                                       const float* __restrict__ WTS, int SLOTS, const float* __restrict__ SH,
                                       float eps) {
  th_d8::wb_moe_sum_impl<false, true, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                              const __nv_bfloat16* __restrict__ INJ,
                                              const __nv_bfloat16* __restrict__ MOE_BF16,
                                              const float* __restrict__ WTS, int SLOTS,
                                              const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_moe_sum_impl<true, true, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps);
}



// ---- V17-B2 & V17-B3: Hardware discard.global.L2 WB + 1-CTA Zero-Normalizer Direct-MXFP8 Down (0 spills, 0 bit diffs!) ----

extern "C" __global__ void __launch_bounds__(th_d8::FM32_THREADS, 1)
    tf_thor_hc_down_d8_from_mx8_32_1c(const uint8_t* __restrict__ H_MX8, const uint8_t* __restrict__ H_SF,
                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                      __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh_mx8) {
  th_d8::down_from_mx8_1c_impl<32, false>(H_MX8, H_SF, WT, ACT, INJ, M, N, &tmh_mx8);
}

extern "C" __global__ void __launch_bounds__(th_d8::FM32_THREADS, 1)
    tf_thor_hc_down_d8_from_mx8_32_1c_disc(const uint8_t* __restrict__ H_MX8, const uint8_t* __restrict__ H_SF,
                                           const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                           __nv_bfloat16* __restrict__ INJ, int M, int N,
                                           const __grid_constant__ CUtensorMap tmh_mx8) {
  th_d8::down_from_mx8_1c_impl<32, true>(H_MX8, H_SF, WT, ACT, INJ, M, N, &tmh_mx8);
}

extern "C" __global__ void __launch_bounds__(th_d8::FM64_THREADS, 1)
    tf_thor_hc_down_d8_from_mx8_64_1c(const uint8_t* __restrict__ H_MX8, const uint8_t* __restrict__ H_SF,
                                      const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                      __nv_bfloat16* __restrict__ INJ, int M, int N,
                                      const __grid_constant__ CUtensorMap tmh_mx8) {
  th_d8::down_from_mx8_1c_impl<64, false>(H_MX8, H_SF, WT, ACT, INJ, M, N, &tmh_mx8);
}

extern "C" __global__ void __launch_bounds__(th_d8::FM64_THREADS, 1)
    tf_thor_hc_down_d8_from_mx8_64_1c_disc(const uint8_t* __restrict__ H_MX8, const uint8_t* __restrict__ H_SF,
                                           const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
                                           __nv_bfloat16* __restrict__ INJ, int M, int N,
                                           const __grid_constant__ CUtensorMap tmh_mx8) {
  th_d8::down_from_mx8_1c_impl<64, true>(H_MX8, H_SF, WT, ACT, INJ, M, N, &tmh_mx8);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_slices_bf16_rinv_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                           const __nv_bfloat16* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                           long long RS, int WORLD, int ZERO, float eps) {
  th_d8::wb_vec_impl<4, false, true, false, true, false, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS,
                                                               WORLD, 0, 1, ZERO, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_bf16_rinv_mx8_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                               const __nv_bfloat16* __restrict__ BR,
                                               const __nv_bfloat16* __restrict__ INJ, long long RS, int WORLD, int ZERO,
                                               float eps, const float* __restrict__ SCALE,
                                               uint8_t* __restrict__ H_MX8, uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_vec_impl<4, false, true, false, true, true, true>(H, HOUT, nullptr, RINV, BR, INJ, nullptr, nullptr, RS,
                                                              WORLD, 0, 1, ZERO, eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe16_shbf16_rinv_v163_disc(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                              const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                              const float* __restrict__ WTS, int TOPK, int SLOTS,
                                              const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_moe16_shbf16_rinv_v163_impl<false, true>(H, HOUT, RINV, INJ, Y, WTS, TOPK, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_rinv_v163_mx8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                             const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                             const float* __restrict__ WTS, int TOPK, int SLOTS,
                                             const __nv_bfloat16* __restrict__ SH, float eps,
                                             const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                             uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe16_shbf16_rinv_v163_impl<true, false>(H, HOUT, RINV, INJ, Y, WTS, TOPK, SLOTS, SH, eps, SCALE, H_MX8,
                                                     H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_rinv_v163_mx8_disc(const __nv_bfloat16* H, __nv_bfloat16* HOUT,
                                                  float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
                                                  const float* __restrict__ Y, const float* __restrict__ WTS, int TOPK,
                                                  int SLOTS, const __nv_bfloat16* __restrict__ SH, float eps,
                                                  const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                  uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe16_shbf16_rinv_v163_impl<true, true>(H, HOUT, RINV, INJ, Y, WTS, TOPK, SLOTS, SH, eps, SCALE, H_MX8,
                                                    H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_rinv_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                       const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                       const float* __restrict__ WTS, int SLOTS, const float* __restrict__ SH,
                                       float eps) {
  th_d8::wb_moe_sum_impl<false, true, false, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_shbf16_rinv_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                              const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                              const float* __restrict__ WTS, int SLOTS,
                                              const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_moe_sum_impl<true, true, false, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_rinv_mx8_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                           const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                           const float* __restrict__ WTS, int SLOTS, const float* __restrict__ SH,
                                           float eps, const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                           uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<false, true, true, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps,
                                                         SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_shbf16_rinv_mx8_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT,
                                                  float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
                                                  const float* __restrict__ MOE_F32, const float* __restrict__ WTS,
                                                  int SLOTS, const __nv_bfloat16* __restrict__ SH, float eps,
                                                  const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                  uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<true, true, true, false, true>(H, HOUT, nullptr, RINV, INJ, MOE_F32, WTS, SLOTS, SH, eps,
                                                        SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_bf16_rinv_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                            const __nv_bfloat16* __restrict__ INJ,
                                            const __nv_bfloat16* __restrict__ MOE_BF16, const float* __restrict__ WTS,
                                            int SLOTS, const float* __restrict__ SH, float eps) {
  th_d8::wb_moe_sum_impl<false, true, false, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT,
                                                   float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
                                                   const __nv_bfloat16* __restrict__ MOE_BF16,
                                                   const float* __restrict__ WTS, int SLOTS,
                                                   const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_moe_sum_impl<true, true, false, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                           const __nv_bfloat16* __restrict__ INJ,
                                           const __nv_bfloat16* __restrict__ MOE_BF16, const float* __restrict__ WTS,
                                           int SLOTS, const float* __restrict__ SH, float eps,
                                           const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                           uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<false, true, true, true, false>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps,
                                                         SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_mx8_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT,
                                                  float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
                                                  const __nv_bfloat16* __restrict__ MOE_BF16,
                                                  const float* __restrict__ WTS, int SLOTS,
                                                  const __nv_bfloat16* __restrict__ SH, float eps,
                                                  const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                  uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<true, true, true, true, false>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps,
                                                        SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_rinv_mx8_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT, float4* __restrict__ RINV,
                                                const __nv_bfloat16* __restrict__ INJ,
                                                const __nv_bfloat16* __restrict__ MOE_BF16,
                                                const float* __restrict__ WTS, int SLOTS,
                                                const __nv_bfloat16* __restrict__ SH, float eps,
                                                const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<false, true, true, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps,
                                                        SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_rinv_mx8_disc_d8(const __nv_bfloat16* H, __nv_bfloat16* HOUT,
                                                       float4* __restrict__ RINV,
                                                       const __nv_bfloat16* __restrict__ INJ,
                                                       const __nv_bfloat16* __restrict__ MOE_BF16,
                                                       const float* __restrict__ WTS, int SLOTS,
                                                       const __nv_bfloat16* __restrict__ SH, float eps,
                                                       const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                       uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_moe_sum_impl<true, true, true, true, true>(H, HOUT, nullptr, RINV, INJ, MOE_BF16, WTS, SLOTS, SH, eps,
                                                       SCALE, H_MX8, H_SF, M_ROWS);
}


// ---- V17-B4 (Tier-2 Opt-In, Default OFF): Block-32 Symmetric INT8 + BF16-Scale Compressed 4-Stream H ----
// Cuts H DRAM traffic by ~47% (~39 GB @ 32K) across prefill layers L1..L38 using in-place s.h storage (0 extra VRAM!):
//   H_I8  = [M, 8192] int8_t        (8,192 B/row, 256B aligned)
//   H_ISC = [M, 256]  __nv_bfloat16 (  512 B/row, 256B aligned, 1 BF16 scale per 32-elem block)
namespace th_d8 {

__device__ __forceinline__ void i8_dequant_u2(uint2 q8, float sc_f, float (&hv)[8]) {
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int8_t v0 = static_cast<int8_t>((q8.x >> (8 * e)) & 0xFFu);
    const int8_t v1 = static_cast<int8_t>((q8.y >> (8 * e)) & 0xFFu);
    hv[e] = __fmul_rn(static_cast<float>(v0), sc_f);
    hv[4 + e] = __fmul_rn(static_cast<float>(v1), sc_f);
  }
}

__device__ __forceinline__ void i8_quant_block32(float (&hv)[8], uint2& out_q8, __nv_bfloat16& out_sc) {
  float amax = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) amax = fmaxf(amax, fabsf(hv[e]));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  const __nv_bfloat16 sc_bf = __float2bfloat16_rn(__fmul_rn(amax, 1.0f / 127.0f));
  const float sc_f = __bfloat162float(sc_bf);
  const float inv_sc = (sc_f > 0.0f) ? __fdividef(1.0f, sc_f) : 0.0f;
  uint32_t q0 = 0u, q1 = 0u;
#pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int qi0 = __float2int_rn(fminf(fmaxf(__fmul_rn(hv[e], inv_sc), -127.0f), 127.0f));
    const int qi1 = __float2int_rn(fminf(fmaxf(__fmul_rn(hv[4 + e], inv_sc), -127.0f), 127.0f));
    q0 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi0))) << (8 * e));
    q1 |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi1))) << (8 * e));
    hv[e] = rbf(__fmul_rn(static_cast<float>(qi0), sc_f));
    hv[4 + e] = rbf(__fmul_rn(static_cast<float>(qi1), sc_f));
  }
  out_q8 = make_uint2(q0, q1);
  out_sc = sc_bf;
}

__device__ __forceinline__ void h_bf16_to_i8_impl(const __nv_bfloat16* __restrict__ H_BF16, int8_t* __restrict__ H_I8,
                                                  __nv_bfloat16* __restrict__ H_ISC, int M) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (r >= M) return;
  const int d0 = c * 256 + lane * 8;
  const int blk = c * 8 + (lane >> 2);
  const long long at0 = (long long)r * W + d0;
#if TF_TH_TC
  const uint64_t pol_evict = evict_first();
#endif
#pragma unroll
  for (int s = 0; s < S; ++s) {
#if TF_TH_TC
    const uint4 bv = ld_evict_256_v4(H_BF16 + at0 + (long long)s * D, pol_evict);
#else
    const uint4 bv = *reinterpret_cast<const uint4*>(H_BF16 + at0 + (long long)s * D);
#endif
    float hv[8] = {lo(bv.x), hi(bv.x), lo(bv.y), hi(bv.y), lo(bv.z), hi(bv.z), lo(bv.w), hi(bv.w)};
    uint2 q8;
    __nv_bfloat16 sc_bf;
    i8_quant_block32(hv, q8, sc_bf);
#if TF_TH_TC
    st_cs_u2(H_I8 + at0 + (long long)s * D, q8);
#else
    *reinterpret_cast<uint2*>(H_I8 + at0 + (long long)s * D) = q8;
#endif
    if ((lane & 3) == 0) H_ISC[(long long)r * 256 + s * 64 + blk] = sc_bf;
  }
}

__device__ __forceinline__ void h_i8_to_bf16_impl(const int8_t* __restrict__ H_I8,
                                                  const __nv_bfloat16* __restrict__ H_ISC,
                                                  __nv_bfloat16* __restrict__ H_BF16, int M) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (r >= M) return;
  const int d0 = c * 256 + lane * 8;
  const int blk = c * 8 + (lane >> 2);
  const long long at0 = (long long)r * W + d0;
#if TF_TH_TC
  const uint64_t pol_evict = evict_first();
#endif
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const uint2 q8 = *reinterpret_cast<const uint2*>(H_I8 + at0 + (long long)s * D);
    const float sc_f = __bfloat162float(__ldg(H_ISC + (long long)r * 256 + s * 64 + blk));
    float hv[8];
    i8_dequant_u2(q8, sc_f, hv);
#if TF_TH_TC
    const uint4 packed = make_uint4(f2bf2(hv[0], hv[1]), f2bf2(hv[2], hv[3]), f2bf2(hv[4], hv[5]), f2bf2(hv[6], hv[7]));
    st_cs_v4(H_BF16 + at0 + (long long)s * D, packed);
    (void)pol_evict;
#else
    const uint4 packed = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
    *reinterpret_cast<uint4*>(H_BF16 + at0 + (long long)s * D) = packed;
#endif
  }
}

// Unified Block-32 INT8 H writeback + direct RINV + L2-hot H_MX8 emit (+ optional hardware discard.global.L2!).
// MODE: 0 = mode0, 4 = slices (BF16 BR), 2 = moe16_v163 (BF16 SH), 3 = moe_sum (FP32 or BF16 MOE_IN, FP32 or BF16 SH).
template <int MODE, bool SH_BF16, bool MOE_BF16, bool DISCARD_L2, bool WRITE_MX8 = true>
__device__ __forceinline__ void wb_i8_mx8_impl(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                               const __nv_bfloat16* __restrict__ INJ, const void* __restrict__ BR_OR_MOE,
                                               const float* __restrict__ Y, const float* __restrict__ WTS, int SLOTS,
                                               const void* __restrict__ SH, int ZERO, float eps,
                                               const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                               uint8_t* __restrict__ H_SF, int M_ROWS) {
  const int r = blockIdx.x, c = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
  const int blk = c * 8 + (lane >> 2);
  const long long at0 = (long long)r * W + d0;
  const long long rd0 = (long long)r * D + d0;
#if TF_TH_TC
  const uint64_t pol_keep = evict_last();
  const uint64_t pol_evict = evict_first();
#else
  const uint64_t pol_keep = 0ull;
  const uint64_t pol_evict = 0ull;
#endif
  if constexpr (WRITE_MX8) {
    if (r >= M_ROWS) {
      emit_mx8_tail_sf_d8(H_SF, r, c, lane, pol_keep);
      return;
    }
  } else {
    (void)M_ROWS; (void)SCALE; (void)H_MX8; (void)H_SF;
  }

  uint32_t bp0 = 0u, bp1 = 0u, bp2 = 0u, bp3 = 0u;
  if constexpr (MODE == 4) {
#if TF_TH_TC
    const uint4 bv = ld_evict_256_v4(reinterpret_cast<const __nv_bfloat16*>(BR_OR_MOE) + rd0, pol_evict);
#else
    const uint4 bv = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(BR_OR_MOE) + rd0);
#endif
    float br[8] = {lo(bv.x), hi(bv.x), lo(bv.y), hi(bv.y), lo(bv.z), hi(bv.z), lo(bv.w), hi(bv.w)};
    if constexpr (DISCARD_L2) {
      __syncwarp();
      if ((lane & 7) == 0) v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(BR_OR_MOE) + rd0);
    }
    if (ZERO) {
#pragma unroll
      for (int e = 0; e < 8; ++e) br[e] = __fadd_rn(br[e], 0.0f);
    }
#if TF_TH_TC
    bp0 = f2bf2(br[0], br[1]); bp1 = f2bf2(br[2], br[3]); bp2 = f2bf2(br[4], br[5]); bp3 = f2bf2(br[6], br[7]);
#else
    bp0 = pack(rbf(br[0]), rbf(br[1])); bp1 = pack(rbf(br[2]), rbf(br[3]));
    bp2 = pack(rbf(br[4]), rbf(br[5])); bp3 = pack(rbf(br[6]), rbf(br[7]));
#endif
  } else if constexpr (MODE == 2) {
    const __nv_bfloat16* const y16_base =
        reinterpret_cast<const __nv_bfloat16*>(Y) + (long long)r * SLOTS * 2 * D + D + d0;
    const float* const wts_r = WTS + (long long)r * SLOTS;
    float br[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    {
      uint4 yv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#if TF_TH_TC
        yv[k] = ld_evict_256_v4(y16_base + (long long)k * 2 * D, pol_evict);
#else
        yv[k] = *reinterpret_cast<const uint4*>(y16_base + (long long)k * 2 * D);
#endif
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float wt = __ldg(wts_r + k);
        br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
        br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
        br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
        br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
      }
      if constexpr (DISCARD_L2) {
        __syncwarp();
        if ((lane & 7) == 0) {
#pragma unroll
          for (int k = 0; k < 4; ++k) v17b_l2_discard_128(y16_base + (long long)k * 2 * D);
        }
      }
    }
    asm volatile("" ::: "memory");
    {
      uint4 yv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
#if TF_TH_TC
        yv[k] = ld_evict_256_v4(y16_base + (long long)(k + 4) * 2 * D, pol_evict);
#else
        yv[k] = *reinterpret_cast<const uint4*>(y16_base + (long long)(k + 4) * 2 * D);
#endif
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float wt = __ldg(wts_r + (k + 4));
        br[0] = __fmaf_rn(lo(yv[k].x), wt, br[0]); br[1] = __fmaf_rn(hi(yv[k].x), wt, br[1]);
        br[2] = __fmaf_rn(lo(yv[k].y), wt, br[2]); br[3] = __fmaf_rn(hi(yv[k].y), wt, br[3]);
        br[4] = __fmaf_rn(lo(yv[k].z), wt, br[4]); br[5] = __fmaf_rn(hi(yv[k].z), wt, br[5]);
        br[6] = __fmaf_rn(lo(yv[k].w), wt, br[6]); br[7] = __fmaf_rn(hi(yv[k].w), wt, br[7]);
      }
    }
    {
      const __nv_bfloat16* const shp = reinterpret_cast<const __nv_bfloat16*>(SH) + rd0;
#if TF_TH_TC
      const uint4 sv = ld_evict_256_v4(shp, pol_evict);
#else
      const uint4 sv = *reinterpret_cast<const uint4*>(shp);
#endif
      const float wt8 = __ldg(wts_r + TOPK_D8);
      br[0] = __fmaf_rn(lo(sv.x), wt8, br[0]); br[1] = __fmaf_rn(hi(sv.x), wt8, br[1]);
      br[2] = __fmaf_rn(lo(sv.y), wt8, br[2]); br[3] = __fmaf_rn(hi(sv.y), wt8, br[3]);
      br[4] = __fmaf_rn(lo(sv.z), wt8, br[4]); br[5] = __fmaf_rn(hi(sv.z), wt8, br[5]);
      br[6] = __fmaf_rn(lo(sv.w), wt8, br[6]); br[7] = __fmaf_rn(hi(sv.w), wt8, br[7]);
      if constexpr (DISCARD_L2) {
        __syncwarp();
        if ((lane & 7) == 0) {
#pragma unroll
          for (int k = 4; k < 8; ++k) v17b_l2_discard_128(y16_base + (long long)k * 2 * D);
          v17b_l2_discard_128(shp);
        }
      }
    }
#if TF_TH_TC
    bp0 = f2bf2(br[0], br[1]); bp1 = f2bf2(br[2], br[3]); bp2 = f2bf2(br[4], br[5]); bp3 = f2bf2(br[6], br[7]);
#else
    bp0 = pack(rbf(br[0]), rbf(br[1])); bp1 = pack(rbf(br[2]), rbf(br[3]));
    bp2 = pack(rbf(br[4]), rbf(br[5])); bp3 = pack(rbf(br[6]), rbf(br[7]));
#endif
  } else if constexpr (MODE == 3) {
    float br[8];
    if constexpr (MOE_BF16) {
      const __nv_bfloat16* const mp = reinterpret_cast<const __nv_bfloat16*>(BR_OR_MOE) + rd0;
#if TF_TH_TC
      const uint4 mv = ld_evict_256_v4(mp, pol_evict);
#else
      const uint4 mv = *reinterpret_cast<const uint4*>(mp);
#endif
      br[0] = lo(mv.x); br[1] = hi(mv.x); br[2] = lo(mv.y); br[3] = hi(mv.y);
      br[4] = lo(mv.z); br[5] = hi(mv.z); br[6] = lo(mv.w); br[7] = hi(mv.w);
    } else {
      const float* const mp = reinterpret_cast<const float*>(BR_OR_MOE) + rd0;
#if TF_TH_TC
      const float4 m0 = ld_evict_256_f4(mp, pol_evict);
      const float4 m1 = ld_evict_256_f4(mp + 4, pol_evict);
#else
      const float4 m0 = *reinterpret_cast<const float4*>(mp);
      const float4 m1 = *reinterpret_cast<const float4*>(mp + 4);
#endif
      br[0] = m0.x; br[1] = m0.y; br[2] = m0.z; br[3] = m0.w;
      br[4] = m1.x; br[5] = m1.y; br[6] = m1.z; br[7] = m1.w;
    }
    if (SH != nullptr) {
      const float sh_wt = __ldg(WTS + (long long)r * SLOTS + (SLOTS - 1));
      if constexpr (SH_BF16) {
        const __nv_bfloat16* const shp = reinterpret_cast<const __nv_bfloat16*>(SH) + rd0;
#if TF_TH_TC
        const uint4 sv = ld_evict_256_v4(shp, pol_evict);
#else
        const uint4 sv = *reinterpret_cast<const uint4*>(shp);
#endif
        br[0] = __fmaf_rn(lo(sv.x), sh_wt, br[0]); br[1] = __fmaf_rn(hi(sv.x), sh_wt, br[1]);
        br[2] = __fmaf_rn(lo(sv.y), sh_wt, br[2]); br[3] = __fmaf_rn(hi(sv.y), sh_wt, br[3]);
        br[4] = __fmaf_rn(lo(sv.z), sh_wt, br[4]); br[5] = __fmaf_rn(hi(sv.z), sh_wt, br[5]);
        br[6] = __fmaf_rn(lo(sv.w), sh_wt, br[6]); br[7] = __fmaf_rn(hi(sv.w), sh_wt, br[7]);
      } else {
        const float* const shp = reinterpret_cast<const float*>(SH) + rd0;
#if TF_TH_TC
        const float4 s0 = ld_evict_256_f4(shp, pol_evict);
        const float4 s1 = ld_evict_256_f4(shp + 4, pol_evict);
#else
        const float4 s0 = *reinterpret_cast<const float4*>(shp);
        const float4 s1 = *reinterpret_cast<const float4*>(shp + 4);
#endif
        br[0] = __fmaf_rn(s0.x, sh_wt, br[0]); br[1] = __fmaf_rn(s0.y, sh_wt, br[1]);
        br[2] = __fmaf_rn(s0.z, sh_wt, br[2]); br[3] = __fmaf_rn(s0.w, sh_wt, br[3]);
        br[4] = __fmaf_rn(s1.x, sh_wt, br[4]); br[5] = __fmaf_rn(s1.y, sh_wt, br[5]);
        br[6] = __fmaf_rn(s1.z, sh_wt, br[6]); br[7] = __fmaf_rn(s1.w, sh_wt, br[7]);
      }
    }
    if constexpr (DISCARD_L2) {
      __syncwarp();
      if constexpr (MOE_BF16) {
        if ((lane & 7) == 0) v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(BR_OR_MOE) + rd0);
      } else {
        if ((lane & 3) == 0) v17b_l2_discard_128(reinterpret_cast<const float*>(BR_OR_MOE) + rd0);
      }
      if (SH != nullptr) {
        if constexpr (SH_BF16) {
          if ((lane & 7) == 0) v17b_l2_discard_128(reinterpret_cast<const __nv_bfloat16*>(SH) + rd0);
        } else {
          if ((lane & 3) == 0) v17b_l2_discard_128(reinterpret_cast<const float*>(SH) + rd0);
        }
      }
    }
#if TF_TH_TC
    bp0 = f2bf2(br[0], br[1]); bp1 = f2bf2(br[2], br[3]); bp2 = f2bf2(br[4], br[5]); bp3 = f2bf2(br[6], br[7]);
#else
    bp0 = pack(rbf(br[0]), rbf(br[1])); bp1 = pack(rbf(br[2]), rbf(br[3]));
    bp2 = pack(rbf(br[4]), rbf(br[5])); bp3 = pack(rbf(br[6]), rbf(br[7]));
#endif
  }

  float inj_r[S] = {0.0f, 0.0f, 0.0f, 0.0f};
  if constexpr (MODE != 0) {
    const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r * S));
    inj_r[0] = lo(iv2.x); inj_r[1] = hi(iv2.x); inj_r[2] = lo(iv2.y); inj_r[3] = hi(iv2.y);
  }

  uint4 hs_bf16[S];
  float pss_s[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
#if TF_TH_TC
    const uint2 q_in = ld_l2_256_hint_u2(H_I8 + at0 + (long long)s * D, pol_keep);
#else
    const uint2 q_in = *reinterpret_cast<const uint2*>(H_I8 + at0 + (long long)s * D);
#endif
    const float sc_in = __bfloat162float(__ldg(H_ISC + (long long)r * 256 + s * 64 + blk));
    float hv[8];
    i8_dequant_u2(q_in, sc_in, hv);
    if constexpr (MODE != 0) {
      const float iv = inj_r[s];
      hv[0] = __fmaf_rn(lo(bp0), iv, hv[0]); hv[1] = __fmaf_rn(hi(bp0), iv, hv[1]);
      hv[2] = __fmaf_rn(lo(bp1), iv, hv[2]); hv[3] = __fmaf_rn(hi(bp1), iv, hv[3]);
      hv[4] = __fmaf_rn(lo(bp2), iv, hv[4]); hv[5] = __fmaf_rn(hi(bp2), iv, hv[5]);
      hv[6] = __fmaf_rn(lo(bp3), iv, hv[6]); hv[7] = __fmaf_rn(hi(bp3), iv, hv[7]);
      uint2 q_out;
      __nv_bfloat16 sc_out;
      i8_quant_block32(hv, q_out, sc_out);
#if TF_TH_TC
      st_l2_hint_u2(H_I8 + at0 + (long long)s * D, q_out, pol_keep);
#else
      *reinterpret_cast<uint2*>(H_I8 + at0 + (long long)s * D) = q_out;
#endif
      if ((lane & 3) == 0) H_ISC[(long long)r * 256 + s * 64 + blk] = sc_out;
    } else {
#pragma unroll
      for (int e = 0; e < 8; ++e) hv[e] = rbf(hv[e]);
    }
    if constexpr (WRITE_MX8) {
#if TF_TH_TC
      hs_bf16[s] = make_uint4(f2bf2(hv[0], hv[1]), f2bf2(hv[2], hv[3]), f2bf2(hv[4], hv[5]), f2bf2(hv[6], hv[7]));
#else
      hs_bf16[s] = make_uint4(pack(hv[0], hv[1]), pack(hv[2], hv[3]), pack(hv[4], hv[5]), pack(hv[6], hv[7]));
#endif
    }
    float ss[8];
#pragma unroll
    for (int e = 0; e < 8; ++e) ss[e] = __fmul_rn(hv[e], hv[e]);
    pss_s[s] = slice_sum_vec8(ss);
  }
  if constexpr (WRITE_MX8) {
    emit_rinv_and_mx8_from_smem(RINV, SCALE, H_MX8, H_SF, hs_bf16[0], hs_bf16[1], hs_bf16[2], hs_bf16[3], r, c, lane, at0,
                                d0, pss_s, eps, pol_keep);
  } else {
    emit_rinv_from_smem(RINV, r, c, lane, pss_s, eps, pol_keep);
  }
}

// Tier-2 opt-in upmix_256 reading Block-32 INT8 H (8 KiB/stream TMA SWIZZLE_NONE box, 2x smaller than BF16 H!).
template <int QUANT_MODE, bool WRITE_BF16>
__device__ __forceinline__ void upmix_256_i8_impl(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                                  const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                                  const __nv_bfloat16* __restrict__ H_ISC,
                                                  __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                                  uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                                  float ACT_GS, int M, const CUtensorMap* tmh_i8) {
#if TF_TH_TC
  constexpr int U_HBOX_I8 = BM * DB;  // 8,192 B (128 rows x 64 int8 bytes, SWIZZLE_NONE)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int jt4 = blockIdx.x % (NDT / 4), rt = blockIdx.x / (NDT / 4), m0 = rt * BM;
  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t full = base + U256_BAR;
  const uint32_t empty = full + 8 * U_STAGES;
  const uint32_t accf = empty + 8 * U_STAGES;
  const uint32_t hready = accf + 8;
  const uint32_t scready = hready + 32;
  const uint32_t subdone = scready + 8;
  const uint32_t mixdone = subdone + 8;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + U256_BAR + 12 * 8);
  if (tid == 0) {
    for (int i = 0; i < U_STAGES; ++i) {
      bar_init(full + 8 * i, 1);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    for (int s = 0; s < S; ++s) bar_init(hready + 8 * s, 1);
    bar_init(scready, 1);
    bar_init(subdone, 8);
    bar_init(mixdone, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 9) tm_alloc(su32(slot), 256);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  if (warp == 8) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      for (int sub = 0; sub < 4; ++sub) {
        const int jt = jt4 * 4 + sub;
        if (sub > 0) bar_wait(mixdone, (uint32_t)((sub - 1) & 1));
        bar_expect(full + 0, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 0 * U_STG + U_A, ACT + (long long)(rt * UKB + 0) * (ACT_BLK / 16), ACT_BLK, full + 0,
                      pol_keep);
        bulk_g2s_hint(base + 0 * U_STG + U_B, WT + (long long)(jt * UKB + 0) * (U_TILE / 16), U_TILE, full + 0,
                      pol_keep);
        bar_expect(hready + 0, U_HBOX_I8);
        tma2d_evict(base + U256_H0, tmh_i8, 0 * D + jt * DB, m0, hready + 0);
        if (sub > 0) bar_wait(subdone, (uint32_t)((sub - 1) & 1));
        bar_expect(full + 8, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 1 * U_STG + U_A, ACT + (long long)(rt * UKB + 1) * (ACT_BLK / 16), ACT_BLK, full + 8,
                      pol_keep);
        bulk_g2s_hint(base + 1 * U_STG + U_B, WT + (long long)(jt * UKB + 1) * (U_TILE / 16), U_TILE, full + 8,
                      pol_keep);
        bar_wait(empty + 0, 0);
        bar_expect(full + 0, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 0 * U_STG + U_A, ACT + (long long)(rt * UKB + 2) * (ACT_BLK / 16), ACT_BLK, full + 0,
                      pol_keep);
        bulk_g2s_hint(base + 0 * U_STG + U_B, WT + (long long)(jt * UKB + 2) * (U_TILE / 16), U_TILE, full + 0,
                      pol_keep);
        bar_wait(empty + 8, 0);
        bar_expect(full + 8, ACT_BLK + U_TILE);
        bulk_g2s_hint(base + 1 * U_STG + U_A, ACT + (long long)(rt * UKB + 3) * (ACT_BLK / 16), ACT_BLK, full + 8,
                      pol_keep);
        bulk_g2s_hint(base + 1 * U_STG + U_B, WT + (long long)(jt * UKB + 3) * (U_TILE / 16), U_TILE, full + 8,
                      pol_keep);
        bar_wait(empty + 0, 1);
        bar_expect(scready, S * DB * 4);
#pragma unroll
        for (int s = 0; s < S; ++s) {
          bulk_g2s_hint(base + U256_SC + s * (DB * 4), SCALE + s * D + jt * DB, DB * 4, scready, pol_keep);
        }
        bar_expect(hready + 8, U_HBOX_I8);
        tma2d_evict(base + 0 * U_HBOX, tmh_i8, 1 * D + jt * DB, m0, hready + 8);
        bar_expect(hready + 16, U_HBOX_I8);
        tma2d_evict(base + 1 * U_HBOX, tmh_i8, 2 * D + jt * DB, m0, hready + 16);
        bar_wait(empty + 8, 1);
        bar_expect(hready + 24, U_HBOX_I8);
        tma2d_evict(base + U_STG, tmh_i8, 3 * D + jt * DB, m0, hready + 24);
      }
    }
  } else if (warp == 9) {
    const uint32_t idesc = idesc_bf16(DB);
    for (int sub = 0; sub < 4; ++sub) {
      for (int kb = 0; kb < UKB; ++kb) {
        const int st = kb & 1;
        bar_wait(full + 8 * st, (uint32_t)(kb >> 1));
        tc_after();
        const uint32_t stg = base + st * U_STG;
#pragma unroll
        for (int s = 0; s < S; ++s)
#pragma unroll
          for (int k = 0; k < 4; ++k)
            mma_s(tm + s * DB, kdesc(stg + U_A, BM, k), kdesc(stg + U_B + s * (DB * BK * 2), DB, k), idesc,
                  (kb > 0 || k > 0) ? 1u : 0u);
        commit_e(empty + 8 * st);
      }
      commit_e(accf);
    }
  } else {
    const int q = warp & 3, g = warp >> 2, r = q * 32 + lane, row = m0 + r;
    const bool ok = row < M;
    const float4 ri4 = ok ? __ldg(RINV + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    const uint32_t tl = tm + ((uint32_t)(q * 32) << 16) + 32 * g;
    unsigned char* const mx_row = sm + U256_MX + r * 128;
    float xs0 = 0.0f, xs1 = 0.0f, xs2 = 0.0f, xs3 = 0.0f;
    uint32_t sf_mx8[4] = {0u, 0u, 0u, 0u};
#pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
      const int jt = jt4 * 4 + sub;
      const uint32_t sub_ph = (uint32_t)(sub & 1);
      bar_wait(accf, sub_ph);
      tc_after();
      float xs = 0.0f;
      for (int half = 0; half < 2; ++half) {
        const int c0 = 2 * (2 * g + half), c1 = c0 + 1;
        const int sw0 = (c0 ^ (r & 7)) << 4, sw1 = (c1 ^ (r & 7)) << 4;
        float tot[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) tot[i] = 0.0f;
#pragma unroll
        for (int s = 0; s < S; ++s) {
          if (half == 0) {
            bar_wait(hready + 8 * s, sub_ph);
            if (s == 0) bar_wait(scready, sub_ph);
          }
          uint32_t a[16];
          ld16(tl + s * DB + 16 * half, a);
          const unsigned char* h_row =
              sm + (s == 0 ? U256_H0 : (s == 1 ? 0 : (s == 2 ? U_HBOX : U_STG))) + r * 64;
          const uint4 hv_i8 = *reinterpret_cast<const uint4*>(h_row + (2 * g + half) * 16);
          const uint32_t hw[4] = {hv_i8.x, hv_i8.y, hv_i8.z, hv_i8.w};
          const float sc_h = ok ? __bfloat162float(__ldg(H_ISC + (long long)row * 256 + s * 64 + jt * 2 + g)) : 0.0f;
          const float4* sc = reinterpret_cast<const float4*>(sm + U256_SC + s * (DB * 4) + (32 * g + 16 * half) * 4);
#pragma unroll
          for (int ch = 0; ch < 4; ++ch) {
            const uint32_t w4 = hw[ch];
            const float4 scv = sc[ch];
            const float v0 = rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>(w4 & 0xFFu)), sc_h));
            const float v1 = rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((w4 >> 8) & 0xFFu)), sc_h));
            const float v2 = rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((w4 >> 16) & 0xFFu)), sc_h));
            const float v3 = rbf(__fmul_rn(static_cast<float>(static_cast<int8_t>((w4 >> 24) & 0xFFu)), sc_h));
            const uint32_t nv01 = f2bf2(nrm(v0, ri[s], scv.x), nrm(v1, ri[s], scv.y));
            const uint32_t nv23 = f2bf2(nrm(v2, ri[s], scv.z), nrm(v3, ri[s], scv.w));
            const uint32_t a01 = f2bf2(__uint_as_float(a[4 * ch + 0]), __uint_as_float(a[4 * ch + 1]));
            const uint32_t a23 = f2bf2(__uint_as_float(a[4 * ch + 2]), __uint_as_float(a[4 * ch + 3]));
            const uint32_t sg01 = f2bf2(__fdividef(1.0f, __fadd_rn(1.0f, __expf(-lo(a01)))),
                                        __fdividef(1.0f, __fadd_rn(1.0f, __expf(-hi(a01)))));
            const uint32_t sg23 = f2bf2(__fdividef(1.0f, __fadd_rn(1.0f, __expf(-lo(a23)))),
                                        __fdividef(1.0f, __fadd_rn(1.0f, __expf(-hi(a23)))));
            const uint32_t pr01 = mul_bf2(sg01, nv01);
            const uint32_t pr23 = mul_bf2(sg23, nv23);
            tot[4 * ch + 0] = __fadd_rn(tot[4 * ch + 0], lo(pr01));
            tot[4 * ch + 1] = __fadd_rn(tot[4 * ch + 1], hi(pr01));
            tot[4 * ch + 2] = __fadd_rn(tot[4 * ch + 2], lo(pr23));
            tot[4 * ch + 3] = __fadd_rn(tot[4 * ch + 3], hi(pr23));
          }
        }
        uint32_t mp[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) {
          mp[p] = f2bf2(__fmul_rn(tot[2 * p], 0.25f), __fmul_rn(tot[2 * p + 1], 0.25f));
          if constexpr (WRITE_BF16) {
            xs = __fadd_rn(xs, lo(mp[p]));
            xs = __fadd_rn(xs, hi(mp[p]));
          }
        }
        *reinterpret_cast<uint4*>(mx_row + sw0) = make_uint4(mp[0], mp[1], mp[2], mp[3]);
        *reinterpret_cast<uint4*>(mx_row + sw1) = make_uint4(mp[4], mp[5], mp[6], mp[7]);
      }
      if constexpr (WRITE_BF16) {
        if (sub == 0) xs0 = xs;
        else if (sub == 1) xs1 = xs;
        else if (sub == 2) xs2 = xs;
        else xs3 = xs;
      }
      if (sub < 3) {
        tc_before();
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(mixdone);
      }
      asm volatile("bar.sync 1, 256;\n" ::: "memory");
      const int cc = tid & 7, r0 = tid >> 3;
      if constexpr (QUANT_MODE == 0) {
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          if (m0 + rr < M) {
            const uint4 v = *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4));
            st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, v);
          }
        }
      } else if constexpr (QUANT_MODE == 1) {
        constexpr int CP4_Q = (((D >> 4) + 3) & ~3) >> 2;
        uint32_t sf_steps[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          const bool valid = (m0 + rr) < M;
          const uint4 raw = valid ? *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          if constexpr (WRITE_BF16) {
            if (valid) st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, raw);
          }
          const uint32_t sf4 = upmix_rht4_nvfp4_step(raw, m0 + rr, jt, cc, ACT_GS, OUT_Q, valid);
          if (cc == 0) sf_steps[step] = sf4;
        }
        if (cc == 0) {
          const size_t sf_off = (((size_t)rt * (size_t)CP4_Q + (size_t)jt) << 9) + ((size_t)r0 << 4);
          st_cs_v4(OUT_SF + sf_off, make_uint4(sf_steps[0], sf_steps[1], sf_steps[2], sf_steps[3]));
        }
      } else if constexpr (QUANT_MODE == 2) {
        constexpr unsigned FULL = 0xffffffffu;
        constexpr int CP8_Q = D / 128;
#pragma unroll
        for (int step = 0; step < 4; ++step) {
          const int rr = r0 + step * 32;
          const bool valid = (m0 + rr) < M;
          const uint4 raw = valid ? *reinterpret_cast<const uint4*>(sm + U256_MX + rr * 128 + ((cc ^ (rr & 7)) << 4))
                                  : make_uint4(0u, 0u, 0u, 0u);
          if constexpr (WRITE_BF16) {
            if (valid) st_cs_v4(MIXED + (long long)(m0 + rr) * D + jt * DB + cc * 8, raw);
          }
          float amax = valid ? rht4_epi::blk8_bf16_absmax(raw) : 0.0f;
          amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 1));
          amax = fmaxf(amax, __shfl_xor_sync(FULL, amax, 2));
          uint32_t e = 127u;
          float inv_s = 1.0f;
          rht4_epi::mxfp8_ue8m0_from_amax(amax, valid, e, inv_s);
          uint32_t w0 = 0u, w1 = 0u;
          if (valid) {
            w0 = rht4_epi::cvt_e4m3x4_f32(lo(raw.x) * inv_s, hi(raw.x) * inv_s,
                                          lo(raw.y) * inv_s, hi(raw.y) * inv_s);
            w1 = rht4_epi::cvt_e4m3x4_f32(lo(raw.z) * inv_s, hi(raw.z) * inv_s,
                                          lo(raw.w) * inv_s, hi(raw.w) * inv_s);
          }
          const uint32_t w2 = __shfl_down_sync(FULL, w0, 1);
          const uint32_t w3 = __shfl_down_sync(FULL, w1, 1);
          if (valid && (cc & 1) == 0) {
            st_cs_v4(OUT_Q + (long long)(m0 + rr) * D + jt * DB + cc * 8, make_uint4(w0, w1, w2, w3));
          }
          const uint32_t e_hi = __shfl_down_sync(FULL, e, 4);
          if (cc == 0) {
            const uint32_t pair16 = (e & 0xFFu) | ((e_hi & 0xFFu) << 8);
            if ((sub & 1) == 0) sf_mx8[step] = pair16;
            else sf_mx8[step] |= (pair16 << 16);
          }
        }
        if ((sub & 1) == 1 && cc == 0) {
          const size_t sf_off =
              (((size_t)rt * (size_t)CP8_Q + (size_t)(jt4 * 2 + (sub >> 1))) << 9) + ((size_t)r0 << 4);
          st_cs_v4(OUT_SF + sf_off, make_uint4(sf_mx8[0], sf_mx8[1], sf_mx8[2], sf_mx8[3]));
        }
      }
      if (sub < 3) {
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(subdone);
      }
    }
    if constexpr (WRITE_BF16) {
      if (XSM != nullptr) {
        const uint64_t pol_keep = evict_last();
        float* const sm_xsm = reinterpret_cast<float*>(sm);
        sm_xsm[r * 12 + 0 + g] = xs0;
        sm_xsm[r * 12 + 2 + g] = xs1;
        sm_xsm[r * 12 + 4 + g] = xs2;
        sm_xsm[r * 12 + 6 + g] = xs3;
        asm volatile("bar.sync 1, 256;\n" ::: "memory");
        const int r_x = tid >> 1, h4 = tid & 1;
        if (m0 + r_x < M) {
          const uint4 xv = *reinterpret_cast<const uint4*>(sm_xsm + r_x * 12 + h4 * 4);
          st_l2_hint_v4(XSM + (long long)(m0 + r_x) * (D / 32) + jt4 * 8 + h4 * 4, xv, pol_keep);
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 9) tm_dealloc(tm, 256);
#else
  (void)ACT; (void)WT; (void)RINV; (void)SCALE; (void)H_ISC; (void)MIXED; (void)XSM; (void)OUT_Q; (void)OUT_SF;
  (void)ACT_GS; (void)M; (void)tmh_i8;
#endif
}

}  // namespace th_d8

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_h_bf16_to_i8(const __nv_bfloat16* __restrict__ H_BF16, int8_t* __restrict__ H_I8,
                            __nv_bfloat16* __restrict__ H_ISC, int M) {
  th_d8::h_bf16_to_i8_impl(H_BF16, H_I8, H_ISC, M);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_h_i8_to_bf16(const int8_t* __restrict__ H_I8, const __nv_bfloat16* __restrict__ H_ISC,
                            __nv_bfloat16* __restrict__ H_BF16, int M) {
  th_d8::h_i8_to_bf16_impl(H_I8, H_ISC, H_BF16, M);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_mode0_i8_rinv_mx8_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV, float eps,
                                       const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                       uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<0, false, false, false>(H_I8, H_ISC, RINV, nullptr, nullptr, nullptr, nullptr, 1, nullptr, 0,
                                                eps, SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_bf16_i8_rinv_mx8_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                             const __nv_bfloat16* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                             int ZERO, float eps, const float* __restrict__ SCALE,
                                             uint8_t* __restrict__ H_MX8, uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<4, false, false, false>(H_I8, H_ISC, RINV, INJ, BR, nullptr, nullptr, 1, nullptr, ZERO, eps,
                                                SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_slices_bf16_i8_rinv_mx8_disc_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                  const __nv_bfloat16* __restrict__ BR,
                                                  const __nv_bfloat16* __restrict__ INJ, int ZERO, float eps,
                                                  const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                  uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<4, false, false, true>(H_I8, H_ISC, RINV, INJ, BR, nullptr, nullptr, 1, nullptr, ZERO, eps,
                                               SCALE, H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_i8_rinv_mx8_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                              const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                              const float* __restrict__ WTS, int SLOTS,
                                              const __nv_bfloat16* __restrict__ SH, float eps,
                                              const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                              uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<2, true, false, false>(H_I8, H_ISC, RINV, INJ, nullptr, Y, WTS, SLOTS, SH, 0, eps, SCALE, H_MX8,
                                               H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe16_shbf16_i8_rinv_mx8_disc_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                   const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                                   const float* __restrict__ WTS, int SLOTS,
                                                   const __nv_bfloat16* __restrict__ SH, float eps,
                                                   const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                   uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<2, true, false, true>(H_I8, H_ISC, RINV, INJ, nullptr, Y, WTS, SLOTS, SH, 0, eps, SCALE, H_MX8,
                                              H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_mx8_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                const __nv_bfloat16* __restrict__ INJ,
                                                const float* __restrict__ MOE_F32, const float* __restrict__ WTS,
                                                int SLOTS, const __nv_bfloat16* __restrict__ SH, float eps,
                                                const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<3, true, false, false>(H_I8, H_ISC, RINV, INJ, MOE_F32, nullptr, WTS, SLOTS, SH, 0, eps, SCALE,
                                               H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_mx8_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                     const __nv_bfloat16* __restrict__ INJ,
                                                     const __nv_bfloat16* __restrict__ MOE_BF16,
                                                     const float* __restrict__ WTS, int SLOTS,
                                                     const __nv_bfloat16* __restrict__ SH, float eps,
                                                     const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                     uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<3, true, true, false>(H_I8, H_ISC, RINV, INJ, MOE_BF16, nullptr, WTS, SLOTS, SH, 0, eps, SCALE,
                                              H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_mx8_disc_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                     const __nv_bfloat16* __restrict__ INJ,
                                                     const float* __restrict__ MOE_F32, const float* __restrict__ WTS,
                                                     int SLOTS, const __nv_bfloat16* __restrict__ SH, float eps,
                                                     const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                     uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<3, true, false, true>(H_I8, H_ISC, RINV, INJ, MOE_F32, nullptr, WTS, SLOTS, SH, 0, eps, SCALE,
                                              H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_mx8_disc_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                          const __nv_bfloat16* __restrict__ INJ,
                                                          const __nv_bfloat16* __restrict__ MOE_BF16,
                                                          const float* __restrict__ WTS, int SLOTS,
                                                          const __nv_bfloat16* __restrict__ SH, float eps,
                                                          const float* __restrict__ SCALE, uint8_t* __restrict__ H_MX8,
                                                          uint8_t* __restrict__ H_SF, int M_ROWS) {
  th_d8::wb_i8_mx8_impl<3, true, true, true>(H_I8, H_ISC, RINV, INJ, MOE_BF16, nullptr, WTS, SLOTS, SH, 0, eps, SCALE,
                                             H_MX8, H_SF, M_ROWS);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_i8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                               const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                               const __nv_bfloat16* __restrict__ H_ISC, __nv_bfloat16* __restrict__ MIXED,
                               float* __restrict__ XSM, int M, const __grid_constant__ CUtensorMap tmh_i8) {
  th_d8::upmix_256_i8_impl<0, true>(ACT, WT, RINV, SCALE, H_ISC, MIXED, XSM, nullptr, nullptr, 1.0f, M, &tmh_i8);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_rht4_i8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                    const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                    const __nv_bfloat16* __restrict__ H_ISC, uint8_t* __restrict__ OUT_Q,
                                    uint8_t* __restrict__ OUT_SF, float ACT_GS, int M,
                                    const __grid_constant__ CUtensorMap tmh_i8) {
  th_d8::upmix_256_i8_impl<1, false>(ACT, WT, RINV, SCALE, H_ISC, nullptr, nullptr, OUT_Q, OUT_SF, ACT_GS, M, &tmh_i8);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_rht4_i8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                         const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                         const __nv_bfloat16* __restrict__ H_ISC, __nv_bfloat16* __restrict__ MIXED,
                                         float* __restrict__ XSM, uint8_t* __restrict__ OUT_Q,
                                         uint8_t* __restrict__ OUT_SF, float ACT_GS, int M,
                                         const __grid_constant__ CUtensorMap tmh_i8) {
  th_d8::upmix_256_i8_impl<1, true>(ACT, WT, RINV, SCALE, H_ISC, MIXED, XSM, OUT_Q, OUT_SF, ACT_GS, M, &tmh_i8);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_mx8_i8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                   const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                   const __nv_bfloat16* __restrict__ H_ISC, uint8_t* __restrict__ OUT_Q,
                                   uint8_t* __restrict__ OUT_SF, int M, const __grid_constant__ CUtensorMap tmh_i8) {
  th_d8::upmix_256_i8_impl<2, false>(ACT, WT, RINV, SCALE, H_ISC, nullptr, nullptr, OUT_Q, OUT_SF, 1.0f, M, &tmh_i8);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_mx8_i8(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                        const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                        const __nv_bfloat16* __restrict__ H_ISC, __nv_bfloat16* __restrict__ MIXED,
                                        float* __restrict__ XSM, uint8_t* __restrict__ OUT_Q,
                                        uint8_t* __restrict__ OUT_SF, int M,
                                        const __grid_constant__ CUtensorMap tmh_i8) {
  th_d8::upmix_256_i8_impl<2, true>(ACT, WT, RINV, SCALE, H_ISC, MIXED, XSM, OUT_Q, OUT_SF, 1.0f, M, &tmh_i8);
}


// ---- V17-B4 Zero-H_MX8 Fast Tier-2 PF_I8_H Kernels (<=48-reg 6-CTA/SM WB + direct L2-hot H_I8 1-CTA K128 down!) ----

extern "C" __global__ void __launch_bounds__(th_d8::F32_THREADS, 1)
    tf_thor_hc_down_d8_i8_32_1c_rinv(const __nv_bfloat16* __restrict__ H_ISC, const float4* __restrict__ RINV_IN,
                                     const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                     uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                     const __grid_constant__ CUtensorMap tmh_i8_32) {
  th_d8::down_mx8_32_1c_impl<true>(nullptr, RINV_IN, SCALE, WT, ACT, INJ, M, N, &tmh_i8_32, H_ISC);
}

extern "C" __global__ void __launch_bounds__(th_d8::F64_THREADS, 1)
    tf_thor_hc_down_d8_i8_64_1c_rinv(const __nv_bfloat16* __restrict__ H_ISC, const float4* __restrict__ RINV_IN,
                                     const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                     uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                     const __grid_constant__ CUtensorMap tmh_i8_64) {
  th_d8::down_mx8_64_1c_impl<true>(nullptr, RINV_IN, SCALE, WT, ACT, INJ, M, N, &tmh_i8_64, H_ISC);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_mode0_i8_rinv_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV, float eps) {
  th_d8::wb_i8_mx8_impl<0, false, false, false, false>(H_I8, H_ISC, RINV, nullptr, nullptr, nullptr, nullptr, 1,
                                                       nullptr, 0, eps, nullptr, nullptr, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_slices_bf16_i8_rinv_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                         const __nv_bfloat16* __restrict__ BR, const __nv_bfloat16* __restrict__ INJ,
                                         int ZERO, float eps) {
  th_d8::wb_i8_mx8_impl<4, false, false, false, false>(H_I8, H_ISC, RINV, INJ, BR, nullptr, nullptr, 1, nullptr, ZERO,
                                                       eps, nullptr, nullptr, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe16_shbf16_i8_rinv_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                          const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ Y,
                                          const float* __restrict__ WTS, int SLOTS,
                                          const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_i8_mx8_impl<2, true, false, false, false>(H_I8, H_ISC, RINV, INJ, nullptr, Y, WTS, SLOTS, SH, 0, eps,
                                                      nullptr, nullptr, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_shbf16_i8_rinv_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                            const __nv_bfloat16* __restrict__ INJ, const float* __restrict__ MOE_F32,
                                            const float* __restrict__ WTS, int SLOTS,
                                            const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_i8_mx8_impl<3, true, false, false, false>(H_I8, H_ISC, RINV, INJ, MOE_F32, nullptr, WTS, SLOTS, SH, 0, eps,
                                                      nullptr, nullptr, nullptr, 0);
}

extern "C" __global__ void __launch_bounds__(256, 6)
    tf_thor_hc_wb_moe_sum_bf16_shbf16_i8_rinv_d8(int8_t* H_I8, __nv_bfloat16* H_ISC, float4* __restrict__ RINV,
                                                 const __nv_bfloat16* __restrict__ INJ,
                                                 const __nv_bfloat16* __restrict__ MOE_BF16,
                                                 const float* __restrict__ WTS, int SLOTS,
                                                 const __nv_bfloat16* __restrict__ SH, float eps) {
  th_d8::wb_i8_mx8_impl<3, true, true, false, false>(H_I8, H_ISC, RINV, INJ, MOE_BF16, nullptr, WTS, SLOTS, SH, 0, eps,
                                                     nullptr, nullptr, nullptr, 0);
}

// ==============================================================================================================
// Thor V18 Worker B â€” Proven 100% Lossless HC Suite (+0.000000 dNLL, 0 B spills, 0 memcheck errors, opt-in)
//   1. High-MLP 8-Warp/Row Direct Fused `moe_fold -> hc_wb_moe_sum` (f16/f32/i32/i64; 6.5x-7.07x vs 2-pass, 0 diffs).
//   2. Early-Exit `down_d8_mx8_64_1c_ee_v18` (2-warp `epi_done` mbarrier kills barrier=4.65 tail, 56 regs, 0 spills).
//   3. 2-CTA/SM Bank-Conflict-Free `upmix_256_*_v18` (stride-13 sm_xsm + st_cs_v4, 96 regs, 0 spills, 0 diffs).
// ==============================================================================================================
namespace th_d8 {

constexpr int F64_EE_SMEM = F64_BAR + (4 * F64_STAGES + 2) * 8 + 8;  // 225,912 B (+8B for epi_done!)
static_assert(F64_EE_SMEM + 1024 <= 227 * 1024, "v18 f64_ee fits 1 CTA/SM");

constexpr int V18_FOLD_F16 = 0;
constexpr int V18_FOLD_F32 = 1;
constexpr int V18_FOLD_I32 = 2;
constexpr int V18_FOLD_I64 = 3;

#if TF_TH_TC
__device__ __forceinline__ void st_l2_hint_v4_zero_v18(void* p, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
               :: "l"(p), "r"(0u), "r"(0u), "r"(0u), "r"(0u), "l"(hint) : "memory");
}
#else
__device__ __forceinline__ void st_l2_hint_v4_zero_v18(void* p, uint64_t hint) {
  (void)hint;
  *reinterpret_cast<uint4*>(p) = make_uint4(0u, 0u, 0u, 0u);
}
#endif

__device__ __forceinline__ float slice_sum_packed_v18(uint4 packed) {
  float ss[8];
  const float x0 = lo(packed.x), x1 = hi(packed.x);
  const float x2 = lo(packed.y), x3 = hi(packed.y);
  const float x4 = lo(packed.z), x5 = hi(packed.z);
  const float x6 = lo(packed.w), x7 = hi(packed.w);
  ss[0] = __fmul_rn(x0, x0); ss[1] = __fmul_rn(x1, x1);
  ss[2] = __fmul_rn(x2, x2); ss[3] = __fmul_rn(x3, x3);
  ss[4] = __fmul_rn(x4, x4); ss[5] = __fmul_rn(x5, x5);
  ss[6] = __fmul_rn(x6, x6); ss[7] = __fmul_rn(x7, x7);
  return slice_sum_vec8(ss);
}

__device__ __forceinline__ uint4 fma_h_brp_v18(uint4 hs, uint4 brp, float iv) {
#if TF_TH_TC
  return make_uint4(
      f2bf2(__fmaf_rn(lo(brp.x), iv, lo(hs.x)), __fmaf_rn(hi(brp.x), iv, hi(hs.x))),
      f2bf2(__fmaf_rn(lo(brp.y), iv, lo(hs.y)), __fmaf_rn(hi(brp.y), iv, hi(hs.y))),
      f2bf2(__fmaf_rn(lo(brp.z), iv, lo(hs.z)), __fmaf_rn(hi(brp.z), iv, hi(hs.z))),
      f2bf2(__fmaf_rn(lo(brp.w), iv, lo(hs.w)), __fmaf_rn(hi(brp.w), iv, hi(hs.w))));
#else
  return make_uint4(
      pack(rbf(__fmaf_rn(lo(brp.x), iv, lo(hs.x))), rbf(__fmaf_rn(hi(brp.x), iv, hi(hs.x)))),
      pack(rbf(__fmaf_rn(lo(brp.y), iv, lo(hs.y))), rbf(__fmaf_rn(hi(brp.y), iv, hi(hs.y)))),
      pack(rbf(__fmaf_rn(lo(brp.z), iv, lo(hs.z))), rbf(__fmaf_rn(hi(brp.z), iv, hi(hs.z)))),
      pack(rbf(__fmaf_rn(lo(brp.w), iv, lo(hs.w))), rbf(__fmaf_rn(hi(brp.w), iv, hi(hs.w)))));
#endif
}

// High-MLP 8-warp-per-row Direct Fused `moe_fold -> hc_wb_moe_sum` (256 threads/CTA, 1 row/CTA, all 4 H streams
// loaded in ONE parallel burst matching wb_moe_sum_bf16_shbf16_rinv_d8! 0 B spills, 100% bit-exact!).
template <int FOLD_FMT>
__device__ __forceinline__ void wb_moe_fold_8w_v18_impl(
    __nv_bfloat16* H, float4* __restrict__ RINV, const __nv_bfloat16* __restrict__ INJ,
    void* __restrict__ FOLD_SCRATCH, float fold_inv_scale, const float* __restrict__ WTS, int SLOTS,
    const __nv_bfloat16* __restrict__ SH, float eps, int row_lo, int band_rows, int do_zero, int do_discard) {
  const int r_band = static_cast<int>(blockIdx.x);
  if (r_band >= band_rows) return;
  const int r_global = row_lo + r_band;
  const int c = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int d0 = c * 256 + lane * 8;
  const long long at0 = (long long)r_global * W + d0;
  const long long rd0 = (long long)r_global * D + d0;
  const long long b_row = (long long)r_band * D + d0;
#if TF_TH_TC
  const uint64_t pol_keep = evict_last();
  const uint64_t pol_evict = evict_first();
#else
  const uint64_t pol_keep = 0ull;
  const uint64_t pol_evict = 0ull;
#endif
  const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r_global * S));
  const bool has_sh = (SH != nullptr);
  const float sh_wt = has_sh ? __ldg(WTS + (long long)r_global * SLOTS + (SLOTS - 1)) : 0.0f;

  uint4 hs[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
#if TF_TH_TC
    hs[s] = ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep);
#else
    hs[s] = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
#endif
  }
#if TF_TH_TC
  const uint4 sv = has_sh ? ld_evict_256_v4(SH + rd0, pol_evict) : make_uint4(0u, 0u, 0u, 0u);
#else
  const uint4 sv = has_sh ? *reinterpret_cast<const uint4*>(SH + rd0) : make_uint4(0u, 0u, 0u, 0u);
#endif

  auto fold4_pack = [&](float f0, float f1, float f2, float f3, uint32_t s01, uint32_t s23) -> uint2 {
    if (has_sh) {
      f0 = __fmaf_rn(lo(s01), sh_wt, f0); f1 = __fmaf_rn(hi(s01), sh_wt, f1);
      f2 = __fmaf_rn(lo(s23), sh_wt, f2); f3 = __fmaf_rn(hi(s23), sh_wt, f3);
    }
#if TF_TH_TC
    return make_uint2(f2bf2(f0, f1), f2bf2(f2, f3));
#else
    return make_uint2(pack(rbf(f0), rbf(f1)), pack(rbf(f2), rbf(f3)));
#endif
  };

  uint4 brp;
  if constexpr (FOLD_FMT == V18_FOLD_F16) {
    uint16_t* const sp = reinterpret_cast<uint16_t*>(FOLD_SCRATCH) + b_row;
#if TF_TH_TC
    const uint4 rv = ld_l2_256_hint_v4(sp, do_zero ? pol_keep : pol_evict);
#else
    const uint4 rv = *reinterpret_cast<const uint4*>(sp);
#endif
    if (do_zero) st_l2_hint_v4_zero_v18(sp, pol_keep);
    const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
    const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
    const uint2 lo2 = fold4_pack(p0.x, p0.y, p1.x, p1.y, sv.x, sv.y);
    const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&rv.z));
    const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&rv.w));
    const uint2 hi2 = fold4_pack(p2.x, p2.y, p3.x, p3.y, sv.z, sv.w);
    brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
    if (do_discard && !do_zero) {
      __syncwarp();
      if ((lane & 7) == 0) v17b_l2_discard_128(sp);
    }
#endif
  } else if constexpr (FOLD_FMT == V18_FOLD_F32) {
    float* const sp = reinterpret_cast<float*>(FOLD_SCRATCH) + b_row;
#if TF_TH_TC
    const float4 r0 = ld_evict_256_f4(sp, do_zero ? pol_keep : pol_evict);
    const float4 r1 = ld_evict_256_f4(sp + 4, do_zero ? pol_keep : pol_evict);
#else
    const float4 r0 = *reinterpret_cast<const float4*>(sp);
    const float4 r1 = *reinterpret_cast<const float4*>(sp + 4);
#endif
    if (do_zero) {
      st_l2_hint_v4_zero_v18(sp, pol_keep);
      st_l2_hint_v4_zero_v18(sp + 4, pol_keep);
    }
    const uint2 lo2 = fold4_pack(r0.x, r0.y, r0.z, r0.w, sv.x, sv.y);
    const uint2 hi2 = fold4_pack(r1.x, r1.y, r1.z, r1.w, sv.z, sv.w);
    brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
    if (do_discard && !do_zero) {
      __syncwarp();
      if ((lane & 3) == 0) v17b_l2_discard_128(sp);
    }
#endif
  } else if constexpr (FOLD_FMT == V18_FOLD_I32) {
    int32_t* const sp = reinterpret_cast<int32_t*>(FOLD_SCRATCH) + b_row;
#if TF_TH_TC
    const uint4 r0 = ld_l2_256_hint_v4(sp, do_zero ? pol_keep : pol_evict);
    const uint4 r1 = ld_l2_256_hint_v4(sp + 4, do_zero ? pol_keep : pol_evict);
#else
    const uint4 r0 = *reinterpret_cast<const uint4*>(sp);
    const uint4 r1 = *reinterpret_cast<const uint4*>(sp + 4);
#endif
    if (do_zero) {
      st_l2_hint_v4_zero_v18(sp, pol_keep);
      st_l2_hint_v4_zero_v18(sp + 4, pol_keep);
    }
    const uint2 lo2 = fold4_pack(
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r0.x)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r0.y)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r0.z)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r0.w)), fold_inv_scale), sv.x, sv.y);
    const uint2 hi2 = fold4_pack(
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r1.x)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r1.y)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r1.z)), fold_inv_scale),
        __fmul_rn(static_cast<float>(static_cast<int32_t>(r1.w)), fold_inv_scale), sv.z, sv.w);
    brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
    if (do_discard && !do_zero) {
      __syncwarp();
      if ((lane & 3) == 0) v17b_l2_discard_128(sp);
    }
#endif
  } else {
    int64_t* const sp = reinterpret_cast<int64_t*>(FOLD_SCRATCH) + b_row;
    uint32_t pk[4];
    const uint32_t sv_a[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll 1
    for (int p = 0; p < 4; ++p) {
#if TF_TH_TC
      const uint4 rv = ld_l2_256_hint_v4(sp + 2 * p, do_zero ? pol_keep : pol_evict);
#else
      const uint4 rv = *reinterpret_cast<const uint4*>(sp + 2 * p);
#endif
      if (do_zero) st_l2_hint_v4_zero_v18(sp + 2 * p, pol_keep);
      const int64_t v0 = static_cast<int64_t>((static_cast<uint64_t>(rv.y) << 32) | rv.x);
      const int64_t v1 = static_cast<int64_t>((static_cast<uint64_t>(rv.w) << 32) | rv.z);
      float f0, f1;
#if TF_TH_TC
      asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f0) : "l"(v0));
      asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f1) : "l"(v1));
#else
      f0 = static_cast<float>(v0); f1 = static_cast<float>(v1);
#endif
      f0 = __fmul_rn(f0, fold_inv_scale);
      f1 = __fmul_rn(f1, fold_inv_scale);
      if (has_sh) {
        f0 = __fmaf_rn(lo(sv_a[p]), sh_wt, f0);
        f1 = __fmaf_rn(hi(sv_a[p]), sh_wt, f1);
      }
#if TF_TH_TC
      pk[p] = f2bf2(f0, f1);
#else
      pk[p] = pack(rbf(f0), rbf(f1));
#endif
    }
    brp = make_uint4(pk[0], pk[1], pk[2], pk[3]);
#if TF_TH_TC
    if (do_discard && !do_zero) {
      __syncwarp();
      if ((lane & 1) == 0) v17b_l2_discard_128(sp);
    }
#endif
  }

  const float ivs[4] = {lo(iv2.x), hi(iv2.x), lo(iv2.y), hi(iv2.y)};
  float pss_s[S];
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const uint4 ps = fma_h_brp_v18(hs[s], brp, ivs[s]);
#if TF_TH_TC
    st_l2_hint_v4(H + at0 + (long long)s * D, ps, pol_keep);
#else
    *reinterpret_cast<uint4*>(H + at0 + (long long)s * D) = ps;
#endif
    pss_s[s] = slice_sum_packed_v18(ps);
  }
  emit_rinv_from_smem(RINV, r_band, c, lane, pss_s, eps, pol_keep);
}

// Early-exit 3-stage BM64 K128 down (`epi_done` mbarrier kills barrier=4.65 tail -> 17/20 warps exit immediately!).
template <bool BAR_TICKS = false>
__device__ __forceinline__ void down_mx8_64_1c_ee_v18_impl(
    const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV_IN,
    const float* __restrict__ SCALE, const uint8_t* __restrict__ WT, uint4* __restrict__ ACT,
    __nv_bfloat16* __restrict__ INJ, int M, int N, const CUtensorMap* tmh64) {
#if TF_TH_TC
  (void)H;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = static_cast<int>(blockIdx.x), m0 = rt_64 * BM64;
  if (m0 >= M) {
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < UKB * 8 * BM64; idx += F64_THREADS) {
      const int kb_up = idx / (8 * BM64);
      const int rem = idx - kb_up * (8 * BM64);
      const int kg = rem / BM64;
      const int r_128 = r_off + (rem - kg * BM64);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready = base + F64_BAR;
  const uint32_t b_ready   = raw_ready + 8 * F64_STAGES;
  const uint32_t aready    = b_ready + 8 * F64_STAGES;
  const uint32_t empty     = aready + 8 * F64_STAGES;
  const uint32_t accf      = empty + 8 * F64_STAGES;
  const uint32_t epi_done  = accf + 8;
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + F64_BAR + (4 * F64_STAGES + 2) * 8);

  if (tid == 0) {
    for (int i = 0; i < F64_STAGES; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(b_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 16);
      bar_init(empty + 8 * i, 1);
    }
    bar_init(accf, 1);
    bar_init(epi_done, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int idx = tid; idx < F64_STAGES * 2 * 4 * 64; idx += F64_THREADS) {
    const int st = idx / (2 * 4 * 64);
    const int rem0 = idx - st * (2 * 4 * 64);
    const int half = rem0 / (4 * 64);
    const int rem1 = rem0 - half * (4 * 64);
    const int kg = rem1 / 64;
    const int rr = 64 + (rem1 - kg * 64);
    const int a_base = (half == 0) ? F64_A_E : F64_A_O;
    *reinterpret_cast<uint4*>(sm + st * F64_STG + a_base + kg * (BM * 16) + rr * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  if (tid < F64_STAGES * 64) {
    const int st = tid >> 6;
    const int half = (tid >> 5) & 1;
    const int rr = tid & 31;
    const int sfa_base = (half == 0) ? F64_SFA_E : F64_SFA_O;
    *reinterpret_cast<uint4*>(sm + st * F64_STG + sfa_base + rr * 16) =
        make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (warp == 19) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;

  if (warp == 18) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      constexpr uint32_t tx_raw = (2 * BM64 * BK * 2) + F64_SC_BLK;
      constexpr uint32_t tx_b = 4 * M8_TILE;
      for (int k128 = 0; k128 < F64_NK128; ++k128) {
        const int st = k128 % F64_STAGES;
        bar_wait_t<BAR_TICKS>(empty + 8 * st, (uint32_t)(((k128 / F64_STAGES) & 1) ^ 1));
        const uint32_t stg = base + st * F64_STG;
        const uint32_t rb = raw_ready + 8 * st;
        bar_expect(rb, tx_raw);
        tma2d_hint(stg + F64_RAW_E, tmh64, (2 * k128) * BK, m0, rb, pol_keep);
        tma2d_hint(stg + F64_RAW_O, tmh64, (2 * k128 + 1) * BK, m0, rb, pol_keep);
        bulk_g2s(base + F64_SC + st * F64_SC_BLK, SCALE + k128 * F64_KST, F64_SC_BLK, rb);
        bar_expect(b_ready + 8 * st, tx_b);
        bulk_g2s_hint(stg + F64_B, WT + (long long)k128 * (4 * M8_TILE), tx_b, b_ready + 8 * st, pol_keep);
      }
    }
    return;
  } else if (warp == 19) {
    const uint32_t id128_0 = idesc_mxf8(S2_TN0, 0), id128_1 = idesc_mxf8(S2_TN0, 1);
    const uint32_t id16_0 = idesc_mxf8(S2_TN1, 0), id16_1 = idesc_mxf8(S2_TN1, 1);
    for (int k128 = 0; k128 < F64_NK128; ++k128) {
      const int st = k128 % F64_STAGES;
      const uint32_t ph = (uint32_t)((k128 / F64_STAGES) & 1);
      const uint32_t stg = base + st * F64_STG;
      const uint32_t b_e0 = stg + F64_B;
      const uint32_t b_e1 = b_e0 + M8_TILE;
      const uint32_t b_o0 = b_e1 + M8_TILE;
      const uint32_t b_o1 = b_o0 + M8_TILE;
      const uint32_t tsfa_e  = tm + 272u + (uint32_t)(st * 4);
      const uint32_t tsfa_o  = tm + 288u + (uint32_t)(st * 4);
      const uint32_t tsfb_e0 = tm + 304u + (uint32_t)(st * 4);
      const uint32_t tsfb_e1 = tm + 320u + (uint32_t)(st * 4);
      const uint32_t tsfb_ei = tm + 336u + (uint32_t)(st * 4);
      const uint32_t tsfb_o0 = tm + 352u + (uint32_t)(st * 4);
      const uint32_t tsfb_o1 = tm + 368u + (uint32_t)(st * 4);
      const uint32_t tsfb_oi = tm + 384u + (uint32_t)(st * 4);
      bar_wait_t<BAR_TICKS>(b_ready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfb_e0, sdesc_sf(b_e0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_e1, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_ei, sdesc_sf(b_e1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      cp_sf_e(tsfb_o0, sdesc_sf(b_o0 + M8_B0_BYTES + M8_B1_BYTES));
      cp_sf_e(tsfb_o1, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES));
      if (do_inj) cp_sf_e(tsfb_oi, sdesc_sf(b_o1 + M8_B0_BYTES + M8_B1_BYTES + M8_SF_BYTES));
      bar_wait_t<BAR_TICKS>(aready + 8 * st, ph);
      tc_after();
      cp_sf_e(tsfa_e, sdesc_sf(stg + F64_SFA_E));
      cp_sf_e(tsfa_o, sdesc_sf(stg + F64_SFA_O));
      const uint32_t acc0 = k128 > 0 ? 1u : 0u;
      const uint64_t ae0 = kdesc(stg + F64_A_E, BM, 0);
      const uint64_t ae1 = kdesc(stg + F64_A_E, BM, 1);
      mma_mxf8_e(tm, ae0, kdesc(b_e0, S2_TN0, 0), id128_0, tsfa_e, tsfb_e0, acc0);
      mma_mxf8_e(tm + S2_TN0, ae0, kdesc(b_e1, S2_TN0, 0), id128_0, tsfa_e, tsfb_e1, acc0);
      if (do_inj) mma_mxf8_e(tm + TN0, ae0, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_e, tsfb_ei, acc0);
      mma_mxf8_e(tm, ae1, kdesc(b_e0, S2_TN0, 1), id128_1, tsfa_e, tsfb_e0, 1u);
      mma_mxf8_e(tm + S2_TN0, ae1, kdesc(b_e1, S2_TN0, 1), id128_1, tsfa_e, tsfb_e1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ae1, kdesc(b_e1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_e, tsfb_ei, 1u);
      const uint64_t ao0 = kdesc(stg + F64_A_O, BM, 0);
      const uint64_t ao1 = kdesc(stg + F64_A_O, BM, 1);
      mma_mxf8_e(tm, ao0, kdesc(b_o0, S2_TN0, 0), id128_0, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao0, kdesc(b_o1, S2_TN0, 0), id128_0, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao0, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 0), id16_0, tsfa_o, tsfb_oi, 1u);
      mma_mxf8_e(tm, ao1, kdesc(b_o0, S2_TN0, 1), id128_1, tsfa_o, tsfb_o0, 1u);
      mma_mxf8_e(tm + S2_TN0, ao1, kdesc(b_o1, S2_TN0, 1), id128_1, tsfa_o, tsfb_o1, 1u);
      if (do_inj) mma_mxf8_e(tm + TN0, ao1, kdesc(b_o1 + M8_B0_BYTES, S2_TN1, 1), id16_1, tsfa_o, tsfb_oi, 1u);
      commit_e(empty + 8 * st);
    }
    commit_e(accf);
    bar_wait_t<BAR_TICKS>(epi_done, 0);
    tc_after();
    __syncwarp();
    tm_dealloc(tm, 512);
    return;
  } else if (warp >= 2) {
    const int p = tid - 64;
    const int nwarp = p >> 5, nlane = p & 31;
    const int k32 = nwarp & 3, is_odd = k32 >> 1, kh = k32 & 1;
    const int row_grp = nwarp >> 2, sub = nlane >> 4, q16 = (kh << 1) | sub;
    const int r = (row_grp << 4) | (nlane & 15), row = m0 + r;
    const bool ok = row < M;
    const int raw_base = is_odd ? F64_RAW_O : F64_RAW_E;
    const int raw_off0 = raw_base + r * 128 + (((q16 * 2) ^ (r & 7)) << 4);
    const int a_off = (is_odd ? F64_A_O : F64_A_E) + (int)off_fp8(BM, r, q16 * 16);
    const int sfa_off = (is_odd ? F64_SFA_O : F64_SFA_E) + (r & 31) * 16 + (r >> 5) * 4 + kh;
    const int sc_off = F64_SC + (k32 * 32 + sub * 16) * 4;
    const float4 ri4 = ok ? __ldg(RINV_IN + row) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float ri[4] = {ri4.x, ri4.y, ri4.z, ri4.w};
    int k128 = 0;
    for (int sx = 0; sx < S; ++sx) {
      const float rv = ri[sx];
      for (int kp = 0; kp < F64_PERS128; ++kp, ++k128) {
        const int st = k128 % F64_STAGES;
        bar_wait_t<BAR_TICKS>(raw_ready + 8 * st, (uint32_t)((k128 / F64_STAGES) & 1));
        unsigned char* const stg_p = sm + st * F64_STG;
        const float4* const sc = reinterpret_cast<const float4*>(sm + sc_off + st * F64_SC_BLK);
        const float4 s0 = sc[0], s1 = sc[1], s2 = sc[2], s3 = sc[3];
        const uint4 v0 = ok ? *reinterpret_cast<const uint4*>(stg_p + raw_off0) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 v1 = ok ? *reinterpret_cast<const uint4*>(stg_p + (raw_off0 ^ 16)) : make_uint4(0u, 0u, 0u, 0u);
        const float f0  = nrm(lo(v0.x), rv, s0.x), f1  = nrm(hi(v0.x), rv, s0.y);
        const float f2  = nrm(lo(v0.y), rv, s0.z), f3  = nrm(hi(v0.y), rv, s0.w);
        const float f4  = nrm(lo(v0.z), rv, s1.x), f5  = nrm(hi(v0.z), rv, s1.y);
        const float f6  = nrm(lo(v0.w), rv, s1.z), f7  = nrm(hi(v0.w), rv, s1.w);
        const float f8  = nrm(lo(v1.x), rv, s2.x), f9  = nrm(hi(v1.x), rv, s2.y);
        const float f10 = nrm(lo(v1.y), rv, s2.z), f11 = nrm(hi(v1.y), rv, s2.w);
        const float f12 = nrm(lo(v1.z), rv, s3.x), f13 = nrm(hi(v1.z), rv, s3.y);
        const float f14 = nrm(lo(v1.w), rv, s3.z), f15 = nrm(hi(v1.w), rv, s3.w);
        const float m0_ = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        const float m1_ = fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7)));
        const float m2_ = fmaxf(fmaxf(fabsf(f8), fabsf(f9)), fmaxf(fabsf(f10), fabsf(f11)));
        const float m3_ = fmaxf(fmaxf(fabsf(f12), fabsf(f13)), fmaxf(fabsf(f14), fabsf(f15)));
        float amax = fmaxf(fmaxf(m0_, m1_), fmaxf(m2_, m3_));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint32_t e = 127u;
        float inv_s = 1.0f;
        if (ok && amax > 0.0f) {
          const uint32_t bits = __float_as_uint(amax * (1.0f / 448.0f));
          e = ((bits + 0x007FFFFFu) >> 23) & 0xFFu;
          e = min(max(e, 1u), 254u);
          inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : __uint_as_float(0x00400000u);
        }
        *reinterpret_cast<uint4*>(stg_p + a_off) =
            make_uint4(f4_to_e4m3x4_hc(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s),
                       f4_to_e4m3x4_hc(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s),
                       f4_to_e4m3x4_hc(f8 * inv_s, f9 * inv_s, f10 * inv_s, f11 * inv_s),
                       f4_to_e4m3x4_hc(f12 * inv_s, f13 * inv_s, f14 * inv_s, f15 * inv_s));
        if (sub == 0) stg_p[sfa_off] = static_cast<uint8_t>(e);
        proxy_fence();
        __syncwarp();
        if (nlane == 0) bar_arrive(aready + 8 * st);
      }
    }
    return;
  } else {
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl = tm + ((uint32_t)(warp * 32) << 16);
    const uint64_t pol_keep = evict_last();
    bar_wait_t<BAR_TICKS>(accf, 0);
    tc_after();
    for (int c = 0; c < 8; ++c) {
      uint32_t u[32];
      ld32(tl + 32 * c, u);
#pragma unroll
      for (int g = 0; g < 4; ++g) {
        const int col0 = 32 * c + 8 * g;
        const uint32_t u01 = f2bf2(__uint_as_float(u[8 * g + 0]), __uint_as_float(u[8 * g + 1]));
        const uint32_t u23 = f2bf2(__uint_as_float(u[8 * g + 2]), __uint_as_float(u[8 * g + 3]));
        const uint32_t u45 = f2bf2(__uint_as_float(u[8 * g + 4]), __uint_as_float(u[8 * g + 5]));
        const uint32_t u67 = f2bf2(__uint_as_float(u[8 * g + 6]), __uint_as_float(u[8 * g + 7]));
        const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
        const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
        const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
        const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
        uint4 o;
        o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
        o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
        o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
        o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
        st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16, o,
                      pol_keep);
      }
    }
    if (do_inj) {
      uint32_t v16[16];
      ld16(tl + TN0, v16);
      if (row < M) {
        if (LOW + S <= N) {
          float g[S];
#pragma unroll
          for (int i = 0; i < S; ++i) {
            const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
            g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
          }
          st_cs_u2(INJ + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
        } else {
#pragma unroll
          for (int i = 0; i < S; ++i) {
            if (LOW + i < N) {
              const float v = rbf(__fmul_rn(rbf(__uint_as_float(v16[i])), 0.25f));
              INJ[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
            }
          }
        }
      }
    }
    tc_before();
    __syncwarp();
    if (lane == 0) bar_arrive(epi_done);
    return;
  }
#else
  (void)H; (void)RINV_IN; (void)SCALE; (void)WT; (void)ACT; (void)INJ; (void)M; (void)N; (void)tmh64;
#endif
}


// ==============================================================================================================
// Thor V19 Worker 1 (v19-wHC): Cross-Stage L2-Resident Single-Stream Hyper-Connections (V2 Zero-Stall TMA-In-Place!)
//   1. Single-Pass Per-Stream-Linearity BF16 tcgen05 `fused_wb_down_64_v19` (BM=64, 20 CTAs @ S=1280 = 1.000 wave!):
//        U = sum_s RINV[r, s] * ((H_new_s * SCALE_s) @ W_down_s^T)
//      - ZERO LDG DRAM stalls in worker warps! Hardware TMA 2D (`tmh64` + `tm_br`/`tm_moe`/`tm_sh`/`tm_br_tmp`) loads
//        H_old directly IN-PLACE into top 64 rows of `V19_A` (128B-swizzled, 0 extra SMEM!) + BR/MOE/SH 3-4 stages ahead!
//      - Worker warps run at 100% SMEM+register speed, stream H_new once to L2 (`evict_last`), overwrite V19_A in-place
//        with `H_new * SCALE`, and feed BF16 tcgen05 (`0` MXFP8 quantizer warps, `-0.010` BETTER NLL than MXFP8!).
//      - Wide `ld32`/`st32` epilogue warps (`0..1`) over 512 TMEM cols (`256 U_s + 256 U_total`), `BAR_TICKS=false`!
//      - WB_MODE=2 (moe_sum) stages 5.0 MiB BR_TMP L2-hot on s=0 (`fence.proxy.async.global` once at s=0->s=1), reads
//        BR_TMP via hardware TMA on s=1..3, and issues `discard.global.L2` on s=3 (0 MB DRAM writeback!).
//   2. Partial-Column `C=4` Clean Hook `wb_moe_fold_cols_v19` (`col_lo`, `col_width` multiple of 256, `fold_inv_scale` on
//      all 4 formats f16/f32/i32/i64, PSS slice write + final-col RINV emit) for Combiner zero-Y_sum MoE S2 fusion.
// ==============================================================================================================

constexpr int V19_A = 0;                                        // 16,384 B (128 x 64 BF16, 128B swizzle; top 64 rows TMA H_old!)
constexpr int V19_B0 = BM * BK * 2;                             // 32,768 B (256 x 64 BF16 W_down ACT; B1 & SCALE read via __ldg -> 0 SMEM bank conflicts!)
constexpr int V19_BR = V19_B0 + D_B0_BYTES;                     // 49,152 B (1024B aligned! 8,192 B = 64 x 64 BF16 TMA BR/MOE/BR_TMP)
constexpr int V19_SH = V19_BR + BM64 * BK * 2;                  // 57,344 B (1024B aligned! 8,192 B = 64 x 64 BF16 TMA SH)
constexpr int V19_THREADS = 640;                                // epi 0..1, wb+scale+inj workers 2..17, TMA 18, MMA 19

constexpr int V19_STG_M0 = V19_B0 + D_B0_BYTES;                 // 49,152 B (48 KiB, 1024B aligned)
constexpr int V19_STAGES_M0 = 4;
constexpr int V19_SMEM_M0 = V19_STAGES_M0 * V19_STG_M0 + S * BM64 * 4 + (3 * V19_STAGES_M0 + 2 * S + 2) * 8 + 8;  // 197,816 B

constexpr int V19_STG_SL = V19_BR + BM64 * BK * 2;              // 57,344 B (56 KiB, 1024B aligned)
constexpr int V19_STAGES_SL = 4;
constexpr int V19_SMEM_SL = V19_STAGES_SL * V19_STG_SL + S * BM64 * 4 + (3 * V19_STAGES_SL + 2 * S + 2) * 8 + 8;  // 230,584 B

constexpr int V19_STG_MS = V19_SH + BM64 * BK * 2;              // 65,536 B (64 KiB, 1024B aligned)
constexpr int V19_STAGES_MS = 3;
constexpr int V19_SMEM_MS = V19_STAGES_MS * V19_STG_MS + S * BM64 * 4 + (3 * V19_STAGES_MS + 2 * S + 3) * 8 + 8;  // 197,800 B

static_assert(V19_BR % 1024 == 0 && V19_SH % 1024 == 0, "v19 TMA BR/SH boxes must be 1024B aligned");
static_assert(V19_STG_M0 % 1024 == 0 && V19_STG_SL % 1024 == 0 && V19_STG_MS % 1024 == 0, "v19 stages 1024B aligned");
static_assert(V19_SMEM_M0 + 1024 <= 227 * 1024 && V19_SMEM_SL + 1024 <= 227 * 1024 && V19_SMEM_MS + 1024 <= 227 * 1024,
              "one v19 fused_wb_down CTA per SM");

template <int WB_MODE>
__device__ __forceinline__ void fused_wb_down_64_v19_impl(
    __nv_bfloat16* H, float4* __restrict__ RINV, const float* __restrict__ SCALE,
    const uint4* __restrict__ WT, uint4* __restrict__ ACT,
    const __nv_bfloat16* __restrict__ INJ_IN, __nv_bfloat16* __restrict__ INJ_OUT,
    const float* __restrict__ WTS, __nv_bfloat16* __restrict__ BR_TMP,
    int SLOTS, int HAS_SH, int ZERO, int M, int N, float eps,
    const CUtensorMap* tmh64, const CUtensorMap* tm_br_or_moe,
    const CUtensorMap* tm_sh, const CUtensorMap* tm_br_tmp) {
#if TF_TH_TC
  constexpr int NST = (WB_MODE == 0) ? V19_STAGES_M0 : ((WB_MODE == 4) ? V19_STAGES_SL : V19_STAGES_MS);
  constexpr int STG_B = (WB_MODE == 0) ? V19_STG_M0 : ((WB_MODE == 4) ? V19_STG_SL : V19_STG_MS);
  constexpr int RINV_O = NST * STG_B;
  constexpr int BAR_O = RINV_O + S * BM64 * 4;
  constexpr int NBARS = 3 * NST + 2 * S + 2 + ((WB_MODE == 2) ? 1 : 0);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt_64 = static_cast<int>(blockIdx.x), m0 = rt_64 * BM64;
  if (m0 >= M) {
    const int rt_128 = rt_64 >> 1;
    const int r_off = (rt_64 & 1) << 6;
    for (int idx = tid; idx < UKB * 8 * BM64; idx += V19_THREADS) {
      const int kb_up = idx / (8 * BM64);
      const int rem = idx - kb_up * (8 * BM64);
      const int kg = rem / BM64;
      const int r_128 = r_off + (rem - kg * BM64);
      ACT[(long long)(rt_128 * UKB + kb_up) * (ACT_BLK / 16) + (long long)kg * BM + r_128] =
          make_uint4(0u, 0u, 0u, 0u);
    }
    return;
  }

  extern __shared__ __align__(1024) unsigned char sm[];
  const uint32_t base = su32(sm);
  const uint32_t raw_ready   = base + BAR_O;                   // NST stages
  const uint32_t aready      = raw_ready + 8 * NST;            // NST stages
  const uint32_t empty       = aready + 8 * NST;               // NST stages
  const uint32_t stream_done = empty + 8 * NST;                // S streams
  const uint32_t rinv_ready  = stream_done + 8 * S;            // S streams
  const uint32_t us_free     = rinv_ready + 8 * S;             // 1 barrier (count=2)
  const uint32_t epi_done    = us_free + 8;                    // 1 barrier (count=2)
  const uint32_t br_tmp_rdy  = epi_done + 8;                   // 1 barrier (WB_MODE==2, count=16)
  uint32_t* slot = reinterpret_cast<uint32_t*>(sm + BAR_O + NBARS * 8);

  if (tid == 0) {
    for (int i = 0; i < NST; ++i) {
      bar_init(raw_ready + 8 * i, 1);
      bar_init(aready + 8 * i, 16);
      bar_init(empty + 8 * i, 1);
    }
    for (int s = 0; s < S; ++s) {
      bar_init(stream_done + 8 * s, 1);
      bar_init(rinv_ready + 8 * s, 16);
    }
    bar_init(us_free, 2);
    bar_init(epi_done, 2);
    if constexpr (WB_MODE == 2) bar_init(br_tmp_rdy, 16);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  // Zero padded rows 64..127 of A_smem across all NST stages once (top 64 rows are overwritten in-place by TMA H_old).
  for (int idx = tid; idx < NST * 64 * 8; idx += V19_THREADS) {
    const int st = idx >> 9;
    const int rem = idx & 511;
    const int rr = 64 + (rem >> 3);
    const int kg = rem & 7;
    *reinterpret_cast<uint4*>(sm + st * STG_B + V19_A + rr * 128 + ((kg ^ (rr & 7)) << 4)) =
        make_uint4(0u, 0u, 0u, 0u);
  }
  if (warp == 19) tm_alloc(su32(slot), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot;
  const bool do_inj = N > LOW;

  if (warp == 18) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last();
      const uint64_t pol_evict = evict_first();
      constexpr uint32_t H_BOX = BM64 * BK * 2;  // 8,192 B
      for (int kb = 0; kb < NKB; ++kb) {
        const int s = kb >> 5;
        const int k_in_s = kb & 31;
        if constexpr (WB_MODE == 2) {
          if (kb == PERS) {
            // Wait once for s==0 worker stores to BR_TMP + fence.proxy.async.global before TMA reads BR_TMP!
            bar_wait(br_tmp_rdy, 0);
          }
        }
        const int st = kb % NST;
        const uint32_t eph = (uint32_t)(((kb / NST) & 1) ^ 1);
        bar_wait(empty + 8 * st, eph);
        const uint32_t stg = base + st * STG_B;
        const uint32_t rr = raw_ready + 8 * st;

        uint32_t tx = H_BOX + D_B0_BYTES;
        if constexpr (WB_MODE == 4) {
          tx += H_BOX;
        } else if constexpr (WB_MODE == 2) {
          tx += H_BOX + ((s == 0 && HAS_SH) ? H_BOX : 0u);
        }
        bar_expect(rr, tx);

        // 1. Hardware TMA 2D load of H_old directly into top 64 rows of V19_A (128B-swizzled, L2 evict_last!)
        tma2d_hint(stg + V19_A, tmh64, kb * BK, m0, rr, pol_keep);
        // 2. Hardware TMA 2D load of BR / MOE / SH / BR_TMP!
        if constexpr (WB_MODE == 4) {
          tma2d_hint(stg + V19_BR, tm_br_or_moe, k_in_s * BK, m0, rr, (s < 3) ? pol_keep : pol_evict);
        } else if constexpr (WB_MODE == 2) {
          if (s == 0) {
            tma2d_evict(stg + V19_BR, tm_br_or_moe, k_in_s * BK, m0, rr);
            if (HAS_SH) tma2d_evict(stg + V19_SH, tm_sh, k_in_s * BK, m0, rr);
          } else {
            tma2d_hint(stg + V19_BR, tm_br_tmp, k_in_s * BK, m0, rr, (s < 3) ? pol_keep : pol_evict);
          }
        }
        // 3. Hardware bulk TMA load of L2-hot BF16 W_down B0 ONLY (B1 & SCALE read via __ldg -> 0 SMEM bank conflicts!)
        bulk_g2s_hint(stg + V19_B0, WT + (long long)kb * (D_TILE / 16), D_B0_BYTES, rr, pol_keep);
      }
    }
    return;
  } else if (warp == 19) {
    const uint32_t id256 = idesc_bf16(TN0);
    for (int s = 0; s < S; ++s) {
      if (s > 0) {
        bar_wait(us_free, (uint32_t)((s - 1) & 1));
        tc_after();
      }
      for (int k_in_s = 0; k_in_s < PERS; ++k_in_s) {
        const int kb = s * PERS + k_in_s;
        const int st = kb % NST;
        const uint32_t ph = (uint32_t)((kb / NST) & 1);
        const uint32_t stg = base + st * STG_B;
        bar_wait(aready + 8 * st, ph);
        tc_after();
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint32_t acc = (k_in_s > 0 || k > 0) ? 1u : 0u;
          mma_s(tm, sdesc128_km(stg + V19_A + k * 32), kdesc(stg + V19_B0, TN0, k), id256, acc);
        }
        commit_e(empty + 8 * st);
      }
      commit_e(stream_done + 8 * s);
    }
    bar_wait(epi_done, 0);
    tc_after();
    __syncwarp();
    tm_dealloc(tm, 512);
    return;
  } else if (warp >= 2) {
    const int nwarp = warp - 2;
    const int r = (nwarp << 2) | (lane >> 3);
    const int kgrp = lane & 7;
    const int row = m0 + r;
    const bool ok = row < M;
    const uint64_t pol_keep = evict_last();
    const int row128_off = r * 128 + ((kgrp ^ (r & 7)) << 4);
    float* const sm_rinv = reinterpret_cast<float*>(sm + RINV_O);

    uint2 inj_in_u2 = make_uint2(0u, 0u);
    if constexpr (WB_MODE != 0) {
      if (ok) inj_in_u2 = __ldg(reinterpret_cast<const uint2*>(INJ_IN + (long long)row * S));
    }
    float sh_wt = 0.0f;
    if constexpr (WB_MODE == 2) {
      if (ok && HAS_SH) sh_wt = __ldg(WTS + (long long)row * SLOTS + (SLOTS - 1));
    }

    float inj_tot[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const long long h_row_base = (long long)row * W;
    const long long d_row_base = (long long)row * D;

#pragma unroll 1
    for (int s = 0; s < S; ++s) {
      const float iv = (s == 0) ? lo(inj_in_u2.x) : (s == 1) ? hi(inj_in_u2.x) : (s == 2) ? lo(inj_in_u2.y) : hi(inj_in_u2.y);
      const long long hs_base = h_row_base + (long long)s * D;
      float sum_sq = 0.0f;
      float inj_s[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
      for (int k_in_s = 0; k_in_s < PERS; ++k_in_s) {
        const int kb = s * PERS + k_in_s;
        const int st = kb % NST;
        const uint32_t ph = (uint32_t)((kb / NST) & 1);
        const int d_col = k_in_s * BK + kgrp * 8;

        // Wait for TMA hardware to finish filling stage `st` (ZERO LDG DRAM stalls in worker warps!)
        bar_wait(raw_ready + 8 * st, ph);
        unsigned char* const stg_p = sm + st * STG_B;
        const uint4 h_old = *reinterpret_cast<const uint4*>(stg_p + V19_A + row128_off);

        uint4 h_new = h_old;
        if (ok) {
          if constexpr (WB_MODE == 4) {
            const uint4 br_v = *reinterpret_cast<const uint4*>(stg_p + V19_BR + row128_off);
            float br0 = lo(br_v.x), br1 = hi(br_v.x), br2 = lo(br_v.y), br3 = hi(br_v.y);
            float br4 = lo(br_v.z), br5 = hi(br_v.z), br6 = lo(br_v.w), br7 = hi(br_v.w);
            if (ZERO) {
              br0 = __fadd_rn(br0, 0.0f); br1 = __fadd_rn(br1, 0.0f);
              br2 = __fadd_rn(br2, 0.0f); br3 = __fadd_rn(br3, 0.0f);
              br4 = __fadd_rn(br4, 0.0f); br5 = __fadd_rn(br5, 0.0f);
              br6 = __fadd_rn(br6, 0.0f); br7 = __fadd_rn(br7, 0.0f);
            }
            h_new = make_uint4(
                f2bf2(__fmaf_rn(br0, iv, lo(h_old.x)), __fmaf_rn(br1, iv, hi(h_old.x))),
                f2bf2(__fmaf_rn(br2, iv, lo(h_old.y)), __fmaf_rn(br3, iv, hi(h_old.y))),
                f2bf2(__fmaf_rn(br4, iv, lo(h_old.z)), __fmaf_rn(br5, iv, hi(h_old.z))),
                f2bf2(__fmaf_rn(br6, iv, lo(h_old.w)), __fmaf_rn(br7, iv, hi(h_old.w))));
            st_l2_hint_v4(H + hs_base + d_col, h_new, pol_keep);
          } else if constexpr (WB_MODE == 2) {
            uint4 brp = *reinterpret_cast<const uint4*>(stg_p + V19_BR + row128_off);
            if (s == 0) {
              if (HAS_SH) {
                const uint4 sh_v = *reinterpret_cast<const uint4*>(stg_p + V19_SH + row128_off);
                brp = make_uint4(
                    f2bf2(__fmaf_rn(lo(sh_v.x), sh_wt, lo(brp.x)), __fmaf_rn(hi(sh_v.x), sh_wt, hi(brp.x))),
                    f2bf2(__fmaf_rn(lo(sh_v.y), sh_wt, lo(brp.y)), __fmaf_rn(hi(sh_v.y), sh_wt, hi(brp.y))),
                    f2bf2(__fmaf_rn(lo(sh_v.z), sh_wt, lo(brp.z)), __fmaf_rn(hi(sh_v.z), sh_wt, hi(brp.z))),
                    f2bf2(__fmaf_rn(lo(sh_v.w), sh_wt, lo(brp.w)), __fmaf_rn(hi(sh_v.w), sh_wt, hi(brp.w))));
              }
              st_l2_hint_v4(BR_TMP + d_row_base + d_col, brp, pol_keep);
            } else if (s == 3) {
              // TMA already completed copying BR_TMP[row, k_in_s*64..+63] into SMEM before raw_ready!
              if (kgrp == 0) v17b_l2_discard_128(BR_TMP + d_row_base + d_col);
            }
            h_new = make_uint4(
                f2bf2(__fmaf_rn(lo(brp.x), iv, lo(h_old.x)), __fmaf_rn(hi(brp.x), iv, hi(h_old.x))),
                f2bf2(__fmaf_rn(lo(brp.y), iv, lo(h_old.y)), __fmaf_rn(hi(brp.y), iv, hi(h_old.y))),
                f2bf2(__fmaf_rn(lo(brp.z), iv, lo(h_old.z)), __fmaf_rn(hi(brp.z), iv, hi(h_old.z))),
                f2bf2(__fmaf_rn(lo(brp.w), iv, lo(h_old.w)), __fmaf_rn(hi(brp.w), iv, hi(h_old.w))));
            st_l2_hint_v4(H + hs_base + d_col, h_new, pol_keep);
          }
        }

        const float hv0 = lo(h_new.x), hv1 = hi(h_new.x);
        const float hv2 = lo(h_new.y), hv3 = hi(h_new.y);
        const float hv4 = lo(h_new.z), hv5 = hi(h_new.z);
        const float hv6 = lo(h_new.w), hv7 = hi(h_new.w);
        if (ok) {
          sum_sq = __fmaf_rn(hv0, hv0, sum_sq);
          sum_sq = __fmaf_rn(hv1, hv1, sum_sq);
          sum_sq = __fmaf_rn(hv2, hv2, sum_sq);
          sum_sq = __fmaf_rn(hv3, hv3, sum_sq);
          sum_sq = __fmaf_rn(hv4, hv4, sum_sq);
          sum_sq = __fmaf_rn(hv5, hv5, sum_sq);
          sum_sq = __fmaf_rn(hv6, hv6, sum_sq);
          sum_sq = __fmaf_rn(hv7, hv7, sum_sq);
        }

        // Read SCALE via L1 read-only cache (__ldg) -> 0 SMEM bank conflicts (deletes 655K conflicts/launch!)
        const float4* const sc_g = reinterpret_cast<const float4*>(SCALE + kb * BK) + kgrp * 2;
        const float4 sc0 = __ldg(sc_g), sc1 = __ldg(sc_g + 1);
        const uint4 h_sc = ok ? make_uint4(
            f2bf2(__fmul_rn(hv0, sc0.x), __fmul_rn(hv1, sc0.y)),
            f2bf2(__fmul_rn(hv2, sc0.z), __fmul_rn(hv3, sc0.w)),
            f2bf2(__fmul_rn(hv4, sc1.x), __fmul_rn(hv5, sc1.y)),
            f2bf2(__fmul_rn(hv6, sc1.z), __fmul_rn(hv7, sc1.w)))
            : make_uint4(0u, 0u, 0u, 0u);
        // Overwrite V19_A IN-PLACE and IMMEDIATELY release MMA warp 19 BEFORE INJ dot product!
        *reinterpret_cast<uint4*>(stg_p + V19_A + row128_off) = h_sc;
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(aready + 8 * st);

        // Read W_down INJ (D_B1, 64 KiB total) via L1 constant/read-only cache (__ldg) -> 0 SMEM bank conflicts
        // (deletes 4.59M bank conflicts/launch!) AND overlaps 100% with tcgen05.mma!
        if (do_inj && ok) {
          const float a0 = lo(h_sc.x), a1 = hi(h_sc.x), a2 = lo(h_sc.y), a3 = hi(h_sc.y);
          const float a4 = lo(h_sc.z), a5 = hi(h_sc.z), a6 = lo(h_sc.w), a7 = hi(h_sc.w);
          const uint4* const b1_g = WT + (long long)kb * (D_TILE / 16) + (D_B0_BYTES / 16) + kgrp * TN1;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const uint4 wv = __ldg(b1_g + i);
            float acc = inj_s[i];
            acc = __fmaf_rn(a0, lo(wv.x), acc);
            acc = __fmaf_rn(a1, hi(wv.x), acc);
            acc = __fmaf_rn(a2, lo(wv.y), acc);
            acc = __fmaf_rn(a3, hi(wv.y), acc);
            acc = __fmaf_rn(a4, lo(wv.z), acc);
            acc = __fmaf_rn(a5, hi(wv.z), acc);
            acc = __fmaf_rn(a6, lo(wv.w), acc);
            acc = __fmaf_rn(a7, hi(wv.w), acc);
            inj_s[i] = acc;
          }
        }
      }

      if constexpr (WB_MODE == 2) {
        if (s == 0) {
          // Make all 32 generic-proxy BR_TMP stores visible to TMA async proxy once at s=0->s=1!
          asm volatile("fence.proxy.async.global;\n" ::: "memory");
          __syncwarp();
          if (lane == 0) bar_arrive(br_tmp_rdy);
        }
      }

      constexpr unsigned FULL = 0xffffffffu;
      sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(FULL, sum_sq, 4));
      sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(FULL, sum_sq, 2));
      sum_sq = __fadd_rn(sum_sq, __shfl_xor_sync(FULL, sum_sq, 1));
      const float ri_s = ok ? __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(sum_sq, (float)D), eps))) : 0.0f;
      if (kgrp == 0) sm_rinv[s * BM64 + r] = ri_s;
      if (do_inj) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          float v = inj_s[i];
          v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 4));
          v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 2));
          v = __fadd_rn(v, __shfl_xor_sync(FULL, v, 1));
          if (kgrp == 0) inj_tot[i] = __fmaf_rn(ri_s, v, inj_tot[i]);
        }
      }
      __syncwarp();
      if (lane == 0) bar_arrive(rinv_ready + 8 * s);
    }

    if (do_inj && ok && kgrp == 0) {
      if (LOW + S <= N) {
        float g[S];
#pragma unroll
        for (int i = 0; i < S; ++i) {
          const float v = rbf(__fmul_rn(rbf(inj_tot[i]), 0.25f));
          g[i] = __fmul_rn(2.0f, rbf(tf_sigmoid(v)));
        }
        st_cs_u2(INJ_OUT + (long long)row * S, make_uint2(f2bf2(g[0], g[1]), f2bf2(g[2], g[3])));
      } else {
#pragma unroll
        for (int i = 0; i < S; ++i) {
          if (LOW + i < N) {
            const float v = rbf(__fmul_rn(rbf(inj_tot[i]), 0.25f));
            INJ_OUT[(long long)row * S + i] = __float2bfloat16_rn(__fmul_rn(2.0f, rbf(tf_sigmoid(v))));
          }
        }
      }
    }
    return;
  } else {
    // Epilogue warps 0..1: wide ld32 / st32 over 512 TMEM cols (256 U_s + 256 U_total)
    const int r = tid, row = m0 + r;
    const int rt_128 = rt_64 >> 1;
    const int r_128 = ((rt_64 & 1) << 6) + r;
    const uint32_t tl_s   = tm + ((uint32_t)(warp * 32) << 16);
    const uint32_t tl_tot = tl_s + 256u;
    const uint64_t pol_keep = evict_last();
    const float* const sm_rinv = reinterpret_cast<const float*>(sm + RINV_O);

#pragma unroll 1
    for (int s = 0; s < S; ++s) {
      bar_wait(rinv_ready + 8 * s, 0);
      bar_wait(stream_done + 8 * s, 0);
      tc_after();
      const float ri_s = sm_rinv[s * BM64 + r];

      if (s == 0) {
        for (int c = 0; c < 8; ++c) {
          uint32_t u[32];
          ld32(tl_s + 32 * c, u);
#pragma unroll
          for (int j = 0; j < 32; ++j) u[j] = __float_as_uint(__fmul_rn(ri_s, __uint_as_float(u[j])));
          st32(tl_tot + 32 * c, u);
        }
        tc_before();
        __syncwarp();
        if (lane == 0) bar_arrive(us_free);
      } else if (s < 3) {
        for (int c = 0; c < 16; ++c) {
          uint32_t u[16], acc[16];
          ld16(tl_s + 16 * c, u);
          ld16(tl_tot + 16 * c, acc);
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            acc[j] = __float_as_uint(__fmaf_rn(ri_s, __uint_as_float(u[j]), __uint_as_float(acc[j])));
          }
          st16(tl_tot + 16 * c, acc);
        }
        tm_st_wait();
        tc_before();
        __syncwarp();
        if (lane == 0) bar_arrive(us_free);
      } else {
        for (int c = 0; c < 16; ++c) {
          uint32_t u[16], acc[16];
          ld16(tl_s + 16 * c, u);
          ld16(tl_tot + 16 * c, acc);
#pragma unroll
          for (int g = 0; g < 2; ++g) {
            const int col0 = 16 * c + 8 * g;
            const float f0 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 0]), __uint_as_float(acc[8 * g + 0]));
            const float f1 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 1]), __uint_as_float(acc[8 * g + 1]));
            const float f2 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 2]), __uint_as_float(acc[8 * g + 2]));
            const float f3 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 3]), __uint_as_float(acc[8 * g + 3]));
            const float f4 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 4]), __uint_as_float(acc[8 * g + 4]));
            const float f5 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 5]), __uint_as_float(acc[8 * g + 5]));
            const float f6 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 6]), __uint_as_float(acc[8 * g + 6]));
            const float f7 = __fmaf_rn(ri_s, __uint_as_float(u[8 * g + 7]), __uint_as_float(acc[8 * g + 7]));
            const uint32_t u01 = f2bf2(f0, f1), u23 = f2bf2(f2, f3);
            const uint32_t u45 = f2bf2(f4, f5), u67 = f2bf2(f6, f7);
            const uint32_t v01 = f2bf2(__fmul_rn(lo(u01), 0.25f), __fmul_rn(hi(u01), 0.25f));
            const uint32_t v23 = f2bf2(__fmul_rn(lo(u23), 0.25f), __fmul_rn(hi(u23), 0.25f));
            const uint32_t v45 = f2bf2(__fmul_rn(lo(u45), 0.25f), __fmul_rn(hi(u45), 0.25f));
            const uint32_t v67 = f2bf2(__fmul_rn(lo(u67), 0.25f), __fmul_rn(hi(u67), 0.25f));
            uint4 o;
            o.x = f2bf2(tf_silu(lo(v01)), tf_silu(hi(v01)));
            o.y = f2bf2(tf_silu(lo(v23)), tf_silu(hi(v23)));
            o.z = f2bf2(tf_silu(lo(v45)), tf_silu(hi(v45)));
            o.w = f2bf2(tf_silu(lo(v67)), tf_silu(hi(v67)));
            st_l2_hint_v4(ACT + ((long long)(rt_128 * UKB + col0 / BK) * ACT_BLK + off(BM, r_128, col0 % BK)) / 16,
                          o, pol_keep);
          }
        }
      }
    }
    if (row < M) {
      st_l2_hint_v4(RINV + row,
                    make_uint4(__float_as_uint(sm_rinv[0 * BM64 + r]), __float_as_uint(sm_rinv[1 * BM64 + r]),
                               __float_as_uint(sm_rinv[2 * BM64 + r]), __float_as_uint(sm_rinv[3 * BM64 + r])),
                    pol_keep);
    }
    tc_before();
    __syncwarp();
    if (lane == 0) bar_arrive(epi_done);
    return;
  }
#else
  (void)H; (void)RINV; (void)SCALE; (void)WT; (void)ACT; (void)INJ_IN; (void)INJ_OUT;
  (void)WTS; (void)BR_TMP; (void)SLOTS; (void)HAS_SH; (void)ZERO; (void)M; (void)N; (void)eps;
  (void)tmh64; (void)tm_br_or_moe; (void)tm_sh; (void)tm_br_tmp;
#endif
}

// V19 Combiner Partial-Column `C=4` Clean Hook:
//   Consumes an L2-hot MoE S2 tile `FOLD_SCRATCH[band_rows, col_width]` covering rows [row_lo .. row_lo + band_rows)
//   and columns [col_lo .. col_lo + col_width) (`col_lo`, `col_width` multiples of 256; e.g. `col_width = 512` for C=4).
//   Applies `fold_inv_scale` on ALL 4 formats (f16, f32, i32, i64), folds SH * sh_wt, updates H in place, writes slice
//   squared sums to `PSS`, and when `col_lo + col_width == D && RINV != nullptr` emits `RINV[r_band]` directly!
template <int FOLD_FMT>
__device__ __forceinline__ void wb_moe_fold_cols_v19_impl(
    __nv_bfloat16* H, float* __restrict__ PSS, float4* __restrict__ RINV,
    const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
    float fold_inv_scale, const float* __restrict__ WTS, int SLOTS,
    const __nv_bfloat16* __restrict__ SH, float eps,
    int row_lo, int band_rows, int col_lo, int col_width,
    int do_zero, int do_discard) {
  const int warps_per_row = col_width >> 8;
  const int rows_per_cta = 8 / warps_per_row;
  const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r_in_cta = w / warps_per_row;
  const int w_in_row = w - r_in_cta * warps_per_row;
  const int r_band = static_cast<int>(blockIdx.x) * rows_per_cta + r_in_cta;
  const bool active = r_band < band_rows;
  const int r_abs = row_lo + r_band;
  const int local_d = (w_in_row << 8) + (lane << 3);
  const int d0 = col_lo + local_d;
  const int slice_idx = (col_lo >> 8) + w_in_row;
  const long long at0 = (long long)r_abs * W + d0;
  const long long rd0 = (long long)r_abs * D + d0;
  const long long b_idx = (long long)r_band * col_width + local_d;
#if TF_TH_TC
  const uint64_t pol_keep = evict_last();
  const uint64_t pol_evict = evict_first();
#else
  const uint64_t pol_keep = 0ull;
  const uint64_t pol_evict = 0ull;
  (void)pol_keep; (void)pol_evict;
#endif

  float pss_s[S] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (active) {
    const bool has_sh = (SH != nullptr);
    const float sh_wt = has_sh ? __ldg(WTS + (long long)r_abs * SLOTS + (SLOTS - 1)) : 0.0f;
    const uint2 iv2 = __ldg(reinterpret_cast<const uint2*>(INJ + (long long)r_abs * S));

    uint4 sv = make_uint4(0u, 0u, 0u, 0u);
    if (has_sh) {
#if TF_TH_TC
      sv = ld_evict_256_v4(SH + rd0, pol_evict);
#else
      sv = *reinterpret_cast<const uint4*>(SH + rd0);
#endif
    }

    auto fold4_pack = [&](float f0, float f1, float f2, float f3, uint32_t s01, uint32_t s23) -> uint2 {
      if (fold_inv_scale != 1.0f) {
        f0 = __fmul_rn(f0, fold_inv_scale); f1 = __fmul_rn(f1, fold_inv_scale);
        f2 = __fmul_rn(f2, fold_inv_scale); f3 = __fmul_rn(f3, fold_inv_scale);
      }
      if (has_sh) {
        f0 = __fmaf_rn(lo(s01), sh_wt, f0); f1 = __fmaf_rn(hi(s01), sh_wt, f1);
        f2 = __fmaf_rn(lo(s23), sh_wt, f2); f3 = __fmaf_rn(hi(s23), sh_wt, f3);
      }
#if TF_TH_TC
      return make_uint2(f2bf2(f0, f1), f2bf2(f2, f3));
#else
      return make_uint2(pack(rbf(f0), rbf(f1)), pack(rbf(f2), rbf(f3)));
#endif
    };

    uint4 brp;
    if constexpr (FOLD_FMT == V18_FOLD_F16) {
      uint16_t* const sp = reinterpret_cast<uint16_t*>(FOLD_SCRATCH) + b_idx;
#if TF_TH_TC
      const uint4 rv = ld_l2_256_hint_v4(sp, do_zero ? pol_keep : pol_evict);
#else
      const uint4 rv = *reinterpret_cast<const uint4*>(sp);
#endif
      if (do_zero) st_l2_hint_v4_zero_v18(sp, pol_keep);
      const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&rv.x));
      const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&rv.y));
      const uint2 lo2 = fold4_pack(p0.x, p0.y, p1.x, p1.y, sv.x, sv.y);
      const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&rv.z));
      const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&rv.w));
      const uint2 hi2 = fold4_pack(p2.x, p2.y, p3.x, p3.y, sv.z, sv.w);
      brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
      if (do_discard && !do_zero) {
        __syncwarp();
        if ((lane & 7) == 0) v17b_l2_discard_128(sp);
      }
#endif
    } else if constexpr (FOLD_FMT == V18_FOLD_F32) {
      float* const sp = reinterpret_cast<float*>(FOLD_SCRATCH) + b_idx;
#if TF_TH_TC
      const float4 r0 = ld_evict_256_f4(sp, do_zero ? pol_keep : pol_evict);
      const float4 r1 = ld_evict_256_f4(sp + 4, do_zero ? pol_keep : pol_evict);
#else
      const float4 r0 = *reinterpret_cast<const float4*>(sp);
      const float4 r1 = *reinterpret_cast<const float4*>(sp + 4);
#endif
      if (do_zero) {
        st_l2_hint_v4_zero_v18(sp, pol_keep);
        st_l2_hint_v4_zero_v18(sp + 4, pol_keep);
      }
      const uint2 lo2 = fold4_pack(r0.x, r0.y, r0.z, r0.w, sv.x, sv.y);
      const uint2 hi2 = fold4_pack(r1.x, r1.y, r1.z, r1.w, sv.z, sv.w);
      brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
      if (do_discard && !do_zero) {
        __syncwarp();
        if ((lane & 3) == 0) v17b_l2_discard_128(sp);
      }
#endif
    } else if constexpr (FOLD_FMT == V18_FOLD_I32) {
      int32_t* const sp = reinterpret_cast<int32_t*>(FOLD_SCRATCH) + b_idx;
#if TF_TH_TC
      const uint4 r0 = ld_l2_256_hint_v4(sp, do_zero ? pol_keep : pol_evict);
      const uint4 r1 = ld_l2_256_hint_v4(sp + 4, do_zero ? pol_keep : pol_evict);
#else
      const uint4 r0 = *reinterpret_cast<const uint4*>(sp);
      const uint4 r1 = *reinterpret_cast<const uint4*>(sp + 4);
#endif
      if (do_zero) {
        st_l2_hint_v4_zero_v18(sp, pol_keep);
        st_l2_hint_v4_zero_v18(sp + 4, pol_keep);
      }
      const uint2 lo2 = fold4_pack(
          static_cast<float>(static_cast<int32_t>(r0.x)), static_cast<float>(static_cast<int32_t>(r0.y)),
          static_cast<float>(static_cast<int32_t>(r0.z)), static_cast<float>(static_cast<int32_t>(r0.w)), sv.x, sv.y);
      const uint2 hi2 = fold4_pack(
          static_cast<float>(static_cast<int32_t>(r1.x)), static_cast<float>(static_cast<int32_t>(r1.y)),
          static_cast<float>(static_cast<int32_t>(r1.z)), static_cast<float>(static_cast<int32_t>(r1.w)), sv.z, sv.w);
      brp = make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
#if TF_TH_TC
      if (do_discard && !do_zero) {
        __syncwarp();
        if ((lane & 3) == 0) v17b_l2_discard_128(sp);
      }
#endif
    } else {
      int64_t* const sp = reinterpret_cast<int64_t*>(FOLD_SCRATCH) + b_idx;
      uint32_t pk[4];
      const uint32_t sv_a[4] = {sv.x, sv.y, sv.z, sv.w};
#pragma unroll 1
      for (int p = 0; p < 4; ++p) {
#if TF_TH_TC
        const uint4 rv = ld_l2_256_hint_v4(sp + 2 * p, do_zero ? pol_keep : pol_evict);
#else
        const uint4 rv = *reinterpret_cast<const uint4*>(sp + 2 * p);
#endif
        if (do_zero) st_l2_hint_v4_zero_v18(sp + 2 * p, pol_keep);
        const int64_t v0 = static_cast<int64_t>((static_cast<uint64_t>(rv.y) << 32) | rv.x);
        const int64_t v1 = static_cast<int64_t>((static_cast<uint64_t>(rv.w) << 32) | rv.z);
        float f0, f1;
#if TF_TH_TC
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f0) : "l"(v0));
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f1) : "l"(v1));
#else
        f0 = static_cast<float>(v0); f1 = static_cast<float>(v1);
#endif
        if (fold_inv_scale != 1.0f) {
          f0 = __fmul_rn(f0, fold_inv_scale);
          f1 = __fmul_rn(f1, fold_inv_scale);
        }
        if (has_sh) {
          f0 = __fmaf_rn(lo(sv_a[p]), sh_wt, f0);
          f1 = __fmaf_rn(hi(sv_a[p]), sh_wt, f1);
        }
#if TF_TH_TC
        pk[p] = f2bf2(f0, f1);
#else
        pk[p] = pack(rbf(f0), rbf(f1));
#endif
      }
      brp = make_uint4(pk[0], pk[1], pk[2], pk[3]);
#if TF_TH_TC
      if (do_discard && !do_zero) {
        __syncwarp();
        if ((lane & 1) == 0) v17b_l2_discard_128(sp);
      }
#endif
    }

#pragma unroll
    for (int s = 0; s < S; ++s) {
      const float iv = (s == 0) ? lo(iv2.x) : (s == 1) ? hi(iv2.x) : (s == 2) ? lo(iv2.y) : hi(iv2.y);
#if TF_TH_TC
      const uint4 hv = ld_l2_256_hint_v4(H + at0 + (long long)s * D, pol_keep);
      const uint4 ps = fma_h_brp_v18(hv, brp, iv);
      st_l2_hint_v4(H + at0 + (long long)s * D, ps, pol_keep);
#else
      const uint4 hv = *reinterpret_cast<const uint4*>(H + at0 + (long long)s * D);
      const uint4 ps = fma_h_brp_v18(hv, brp, iv);
      *reinterpret_cast<uint4*>(H + at0 + (long long)s * D) = ps;
#endif
      pss_s[s] = slice_sum_packed_v18(ps);
    }
  }

  const bool is_last_chunk = (col_lo + col_width == D);
  __shared__ __align__(16) float sm_c[8][S];
  if (lane == 0) {
    *reinterpret_cast<float4*>(&sm_c[w][0]) = make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
    if (active && PSS != nullptr && (!is_last_chunk || RINV == nullptr)) {
      *reinterpret_cast<float4*>(PSS + ((long long)r_band * NC + slice_idx) * S) =
          make_float4(pss_s[0], pss_s[1], pss_s[2], pss_s[3]);
    }
  }
  if (is_last_chunk && RINV != nullptr) {
    __syncthreads();
    if (active && w_in_row == 0 && lane < S) {
      float total = 0.0f;
      const int prior_slices = col_lo >> 8;
      for (int k = 0; k < prior_slices; ++k) {
        total = __fadd_rn(total, PSS[((long long)r_band * NC + k) * S + lane]);
      }
      for (int k = 0; k < warps_per_row; ++k) {
        total = __fadd_rn(total, sm_c[r_in_cta * warps_per_row + k][lane]);
      }
      const float ri = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(total, (float)D), eps)));
      const float r0 = __shfl_sync(0xFu, ri, 0);
      const float r1 = __shfl_sync(0xFu, ri, 1);
      const float r2 = __shfl_sync(0xFu, ri, 2);
      const float r3 = __shfl_sync(0xFu, ri, 3);
      if (lane == 0) {
#if TF_TH_TC
        st_l2_hint_v4(RINV + r_band,
                      make_uint4(__float_as_uint(r0), __float_as_uint(r1), __float_as_uint(r2), __float_as_uint(r3)),
                      pol_keep);
#else
        RINV[r_band] = make_float4(r0, r1, r2, r3);
#endif
      }
    }
  }
}
}  // namespace th_d8

// ---- V18: High-MLP 8-Warp/Row Direct Fused `moe_fold -> hc_wb_moe_sum` (6.5x-7.07x vs 2-pass, 0 diffs!) ----

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_f16_rinv_v18(__nv_bfloat16* H, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int do_zero, int do_discard) {
  th_d8::wb_moe_fold_8w_v18_impl<th_d8::V18_FOLD_F16>(
      H, RINV, INJ, FOLD_SCRATCH, 1.0f, WTS, SLOTS, SH, eps, row_lo, band_rows, do_zero, do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_f32_rinv_v18(__nv_bfloat16* H, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int do_zero, int do_discard) {
  th_d8::wb_moe_fold_8w_v18_impl<th_d8::V18_FOLD_F32>(
      H, RINV, INJ, FOLD_SCRATCH, 1.0f, WTS, SLOTS, SH, eps, row_lo, band_rows, do_zero, do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_i32_rinv_v18(__nv_bfloat16* H, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int do_zero, int do_discard) {
  th_d8::wb_moe_fold_8w_v18_impl<th_d8::V18_FOLD_I32>(
      H, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, do_zero, do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_i64_rinv_v18(__nv_bfloat16* H, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int do_zero, int do_discard) {
  th_d8::wb_moe_fold_8w_v18_impl<th_d8::V18_FOLD_I64>(
      H, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, do_zero, do_discard);
}

// ---- V18: Early-Exit 3-Stage BM64 K128 `down_mx8_64_1c_ee_v18` (56 regs, 0 spills, 0 diffs!) ----

extern "C" __global__ void __launch_bounds__(th_d8::F64_THREADS, 1)
    tf_thor_hc_down_d8_mx8_64_1c_ee_v18(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                        const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                        uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                        const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_1c_ee_v18_impl(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh64);
}

// ---- V18: 2-CTA/SM Bank-Conflict-Free `upmix_256_*_v18` (ALL 5 variants, 96 regs, 0 spills, 0 diffs!) ----

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_v18(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,
                                const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<0, true, true>(ACT, WT, RINV, SCALE, MIXED, XSM, nullptr, nullptr, 1.0f, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_rht4_v18(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                     const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                     uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                     float act_gs, int M, const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<1, false, true>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, act_gs, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_rht4_v18(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                          const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                          __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                          uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                          float act_gs, int M, const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<1, true, true>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_mx8_v18(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                    const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                    uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                    int M, const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<2, false, true>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, 1.0f, M, &tmh);
}

extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)
    tf_thor_hc_upmix_d8_256_dual_mx8_v18(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,
                                         const float4* __restrict__ RINV, const float* __restrict__ SCALE,
                                         __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,
                                         uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,
                                         int M, const __grid_constant__ CUtensorMap tmh) {
  th_d8::upmix_256_impl<2, true, true>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, 1.0f, M, &tmh);
}

// ==============================================================================================================
// Thor V19 Worker 1 (`v19-wHC`) Global Entry Points (ALL opt-in via TF_THOR_V19_HC_* = 0 default OFF!)
// ==============================================================================================================

// ---- V19: Single-Pass Stream-Linearity BF16 tcgen05 V2 TMA-In-Place `fused_wb_down_64_v19` ----

extern "C" __global__ void __launch_bounds__(th_d8::V19_THREADS, 1)
    tf_thor_hc_fused_wb_down_64_mode0_v19(__nv_bfloat16* H, float4* __restrict__ RINV,
                                          const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                          uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ_OUT,
                                          int M, int N, float eps,
                                          const __grid_constant__ CUtensorMap tmh64) {
  th_d8::fused_wb_down_64_v19_impl<0>(H, RINV, SCALE, WT, ACT, nullptr, INJ_OUT, nullptr, nullptr,
                                      0, 0, 0, M, N, eps, &tmh64, nullptr, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(th_d8::V19_THREADS, 1)
    tf_thor_hc_fused_wb_down_64_slices_bf16_v19(__nv_bfloat16* H, float4* __restrict__ RINV,
                                                const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                                uint4* __restrict__ ACT, const __nv_bfloat16* __restrict__ INJ_IN,
                                                __nv_bfloat16* __restrict__ INJ_OUT,
                                                int ZERO, int M, int N, float eps,
                                                const __grid_constant__ CUtensorMap tmh64,
                                                const __grid_constant__ CUtensorMap tm_br) {
  th_d8::fused_wb_down_64_v19_impl<4>(H, RINV, SCALE, WT, ACT, INJ_IN, INJ_OUT, nullptr, nullptr,
                                      0, 0, ZERO, M, N, eps, &tmh64, &tm_br, nullptr, nullptr);
}

extern "C" __global__ void __launch_bounds__(th_d8::V19_THREADS, 1)
    tf_thor_hc_fused_wb_down_64_moe_sum_bf16_v19(__nv_bfloat16* H, float4* __restrict__ RINV,
                                                 const float* __restrict__ SCALE, const uint4* __restrict__ WT,
                                                 uint4* __restrict__ ACT, const __nv_bfloat16* __restrict__ INJ_IN,
                                                 __nv_bfloat16* __restrict__ INJ_OUT,
                                                 const float* __restrict__ WTS, __nv_bfloat16* __restrict__ BR_TMP,
                                                 int SLOTS, int HAS_SH, int M, int N, float eps,
                                                 const __grid_constant__ CUtensorMap tmh64,
                                                 const __grid_constant__ CUtensorMap tm_moe,
                                                 const __grid_constant__ CUtensorMap tm_sh,
                                                 const __grid_constant__ CUtensorMap tm_br_tmp) {
  th_d8::fused_wb_down_64_v19_impl<2>(H, RINV, SCALE, WT, ACT, INJ_IN, INJ_OUT, WTS, BR_TMP,
                                      SLOTS, HAS_SH, 0, M, N, eps, &tmh64, &tm_moe, &tm_sh, &tm_br_tmp);
}

// ---- V19: Timed-Barrier `down_mx8_64_1c_ee_bt_v19` (.ticks=10000000) ----

extern "C" __global__ void __launch_bounds__(th_d8::F64_THREADS, 1)
    tf_thor_hc_down_d8_mx8_64_1c_ee_bt_v19(const __nv_bfloat16* __restrict__ H, const float4* __restrict__ RINV,
                                           const float* __restrict__ SCALE, const uint8_t* __restrict__ WT,
                                           uint4* __restrict__ ACT, __nv_bfloat16* __restrict__ INJ, int M, int N,
                                           const __grid_constant__ CUtensorMap tmh64) {
  th_d8::down_mx8_64_1c_ee_v18_impl<true>(H, RINV, SCALE, WT, ACT, INJ, M, N, &tmh64);
}

// ---- V19: `upmix_256_*_v19` (bt = BAR_TICKS only, fs1_nobt = FAST_SIG=1 only, fs1/fs2/fs3 = FAST_SIG + BAR_TICKS) ----

#define TF_V19_DEFINE_UPMIX_SET(SUFFIX, FS, BT)                                                                       \
  extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)                                                   \
      tf_thor_hc_upmix_d8_256_##SUFFIX(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,                   \
                                       const float4* __restrict__ RINV, const float* __restrict__ SCALE,              \
                                       __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM, int M,             \
                                       const __grid_constant__ CUtensorMap tmh) {                                     \
    th_d8::upmix_256_impl<0, true, true, FS, BT>(ACT, WT, RINV, SCALE, MIXED, XSM, nullptr, nullptr, 1.0f, M, &tmh); \
  }                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)                                                   \
      tf_thor_hc_upmix_d8_256_rht4_##SUFFIX(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,              \
                                            const float4* __restrict__ RINV, const float* __restrict__ SCALE,         \
                                            uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,                \
                                            float act_gs, int M, const __grid_constant__ CUtensorMap tmh) {           \
    th_d8::upmix_256_impl<1, false, true, FS, BT>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, act_gs, M,   \
                                                  &tmh);                                                              \
  }                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)                                                   \
      tf_thor_hc_upmix_d8_256_dual_rht4_##SUFFIX(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,         \
                                                 const float4* __restrict__ RINV, const float* __restrict__ SCALE,    \
                                                 __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,          \
                                                 uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,           \
                                                 float act_gs, int M, const __grid_constant__ CUtensorMap tmh) {      \
    th_d8::upmix_256_impl<1, true, true, FS, BT>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, act_gs, M, &tmh);   \
  }                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)                                                   \
      tf_thor_hc_upmix_d8_256_mx8_##SUFFIX(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,               \
                                           const float4* __restrict__ RINV, const float* __restrict__ SCALE,          \
                                           uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,                 \
                                           int M, const __grid_constant__ CUtensorMap tmh) {                          \
    th_d8::upmix_256_impl<2, false, true, FS, BT>(ACT, WT, RINV, SCALE, nullptr, nullptr, OUT_Q, OUT_SF, 1.0f, M,     \
                                                  &tmh);                                                              \
  }                                                                                                                   \
  extern "C" __global__ void __launch_bounds__(th_d8::U_THREADS, 2)                                                   \
      tf_thor_hc_upmix_d8_256_dual_mx8_##SUFFIX(const uint4* __restrict__ ACT, const uint4* __restrict__ WT,          \
                                                const float4* __restrict__ RINV, const float* __restrict__ SCALE,     \
                                                __nv_bfloat16* __restrict__ MIXED, float* __restrict__ XSM,           \
                                                uint8_t* __restrict__ OUT_Q, uint8_t* __restrict__ OUT_SF,            \
                                                int M, const __grid_constant__ CUtensorMap tmh) {                     \
    th_d8::upmix_256_impl<2, true, true, FS, BT>(ACT, WT, RINV, SCALE, MIXED, XSM, OUT_Q, OUT_SF, 1.0f, M, &tmh);     \
  }

TF_V19_DEFINE_UPMIX_SET(bt_v19, 0, true)
TF_V19_DEFINE_UPMIX_SET(fs1_nobt_v19, 1, false)
TF_V19_DEFINE_UPMIX_SET(fs1_v19, 1, true)
#undef TF_V19_DEFINE_UPMIX_SET

// ---- V19: Combiner Partial-Column `C=4` Clean Hook (`wb_moe_fold_cols_*_v19`) ----

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_cols_f16_v19(__nv_bfloat16* H, float* __restrict__ PSS, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int col_lo, int col_width,
                                        int do_zero, int do_discard) {
  th_d8::wb_moe_fold_cols_v19_impl<th_d8::V18_FOLD_F16>(
      H, PSS, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, col_lo, col_width, do_zero,
      do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_cols_f32_v19(__nv_bfloat16* H, float* __restrict__ PSS, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int col_lo, int col_width,
                                        int do_zero, int do_discard) {
  th_d8::wb_moe_fold_cols_v19_impl<th_d8::V18_FOLD_F32>(
      H, PSS, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, col_lo, col_width, do_zero,
      do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_cols_i32_v19(__nv_bfloat16* H, float* __restrict__ PSS, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int col_lo, int col_width,
                                        int do_zero, int do_discard) {
  th_d8::wb_moe_fold_cols_v19_impl<th_d8::V18_FOLD_I32>(
      H, PSS, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, col_lo, col_width, do_zero,
      do_discard);
}

extern "C" __global__ void __launch_bounds__(256, 4)
    tf_thor_hc_wb_moe_fold_cols_i64_v19(__nv_bfloat16* H, float* __restrict__ PSS, float4* __restrict__ RINV,
                                        const __nv_bfloat16* __restrict__ INJ, void* __restrict__ FOLD_SCRATCH,
                                        float inv_scale, const float* __restrict__ WTS, int SLOTS,
                                        const __nv_bfloat16* __restrict__ SH, float eps,
                                        int row_lo, int band_rows, int col_lo, int col_width,
                                        int do_zero, int do_discard) {
  th_d8::wb_moe_fold_cols_v19_impl<th_d8::V18_FOLD_I64>(
      H, PSS, RINV, INJ, FOLD_SCRATCH, inv_scale, WTS, SLOTS, SH, eps, row_lo, band_rows, col_lo, col_width, do_zero,
      do_discard);
}
