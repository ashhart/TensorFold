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
#include <cuda_fp16.h>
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

// ==============================================================================================================
// v12 Moonshot Native Pre-Packed MoE Constants (0 Unpack Warps, 0 wraw SMEM!):
//   NOTE (Blackwell tcgen05 TMEM Hardware Invariant):
//     TMEM's 128 vertical lanes are hard-partitioned across the 4 SM sub-partitions by `warp_id % 4`:
//     EPI MUST start at a multiple-of-4 warp (EPI0 = 0 -> warp % 4 == q) so every epilogue warp reads its own quarter!
//   UP-B8 (tf_thor_up_w4a4_v12):
//     - 20 warps (640 threads/CTA = exact 5 warps/sub-partition -> 96-reg cap, 0 spills!):
//       W0..15=EPI (16 warps = 4 quarters x 4 subs, CW=32, 4-row ILP SwiGLU, SMEM inv_e4m3_sm[128],
//       0-conflict 8-lane q_sm + 1-lane STS.32 epi_sf_sm -> 4x4 byte transpose 32.0/32B out_sf!),
//       W16=WPROD (2D TMA W_up_fp4 + 1D TMA W_up_sfa), W17=BPROD (single 32-lane gather4 warp),
//       W18=SFPROD (32B-coalesced paired-lane XSF), W19=MMAW.
//     - TPU=8 (ALL 8 output tiles = 512 SwiGLU ch/CTA; 8x fewer X_q gathers & XSF loads than UP-W1!).
//     - Dynamic SMEM = bmem(8x16=128 KiB) + wfp4(4x16=64 KiB) + sfa(4x2=8 KiB) + sfb(2x2=4 KiB)
//                      + epi_q(4 subs x 2 bufs x 512 B = 4 KiB) + epi_sf(4 subs x 8 rg x 8 tiles x 16 B = 4 KiB)
//                      = 212 KiB (217,088 B); static <= 3 KiB -> total <= 220 KiB <= 227 KiB!
//     - TMEM = D(2x128=256) + SFB_all(8x16=128) + SFA(4x16=64) = 448 <= 512 cols!
//   DOWN-SUM v12 (tf_thor_down_w4a4_sum_v12) & DOWN-Y16 v12 (tf_thor_down_w4a4_y16_v12):
//     - 19 warps (608 threads/CTA, <= 96 regs, 0 spills): W0..15=EPI (16 warps = 4 quarters x 4 subs, CW=32,
//       0 SMEM / 0 bar_sync, warp-register my_row/my_wt hoisted behind k=0 MMA, 4x4 float transpose + vectorized
//       16B red.relaxed.gpu.global.add.v4.f32 -> 4x fewer atomics & 32.0/32B coalescing!),
//       W16=WPROD (2D TMA W_down_fp4 + 1D TMA 4KiB W_down_sfa), W17=BPROD (2D TMA box={128,128} + 32B-coalesced XSF),
//       W18=MMAW.
//     - Dynamic SMEM = B(2x2x18=72 KiB) + W_tiles(3x2x18=108 KiB) = 180 KiB (184,320 B) <= 192 KiB <= 227 KiB!
//     - TMEM = D(3x128=384) + SFB(2x2x16=64) + SFA(2x2x16=64) = 512 cols exact!
// ==============================================================================================================
constexpr int W4_UP12_EPI0 = 0;
constexpr int W4_UP12_EW = 16;
constexpr int W4_UP12_WPROD = 16;
constexpr int W4_UP12_BPROD = 17;
constexpr int W4_UP12_SFPROD = 18;
constexpr int W4_UP12_MMAW = 19;
constexpr int W4_UP12_THREADS = (W4_UP12_MMAW + 1) * 32;  // 20 warps = 640 threads (5 warps/sub-partition -> 96 regs!)

constexpr int UP12_TPU = 8;
constexpr int UP12_SW = 4;
constexpr int UP12_SFB = 2;
constexpr int UP12_EPI_Q = 4 * 2 * 16 * 32;   // 4,096 B (4 subs x 2 bufs x 16 rows x 32 B)
constexpr int UP12_EPI_SF = 4 * 8 * 8 * 16;   // 4,096 B (4 subs x 8 row_grps x 8 tiles x 4 q x 4 B)
constexpr int UP12_SMEM = UP4_MAX_ST * W4_BFP4 + UP12_SW * W4_WFP4 + UP12_SW * W4_SFST + UP12_SFB * W4_SFST +
                          UP12_EPI_Q + UP12_EPI_SF;

constexpr int W4_DN12_EPI0 = 0;
constexpr int W4_DN12_EW = 16;
constexpr int W4_DN12_WPROD = 16;
constexpr int W4_DN12_BPROD = 17;
constexpr int W4_DN12_MMAW = 18;
constexpr int W4_DN12_THREADS = (W4_DN12_MMAW + 1) * 32;  // 19 warps = 608 threads

constexpr int DN12_TPU_DEFAULT = 2;
constexpr int DN12_SB = 2;
constexpr int DN12_SWT = 3;
constexpr int DN12_ND = 3;
constexpr int DN12_MAX_BANDS = 16;
constexpr int DN12_MAX_E = 512;
constexpr int DN12_SMEM = DN12_SB * DN4_MAX_ST * (W4_BFP4 + W4_SFST) + DN12_SWT * DN4_MAX_ST * (W4_WFP4 + W4_SFST);

// ==============================================================================================================
// v13 Track V13-F4: sm_110a 2-CTA Cluster TMA Multicast MoE (__cluster_dims__(2,1,1), 10 TPC pairs = 20 SMs!)
//   - Halves concurrent active experts (20 -> 10) & concurrent W_up in L2 (22.5 -> 11.25 MiB) + halves W TMA fetches!
//   - UP-v13: 256-tok cluster chunks, 2-lane broadcast inv_e4m3_sm (0 bank conflicts!), 128-bit coalesced out_sf!
//   - DN_Y16_v13: 2-CTA TMA multicast drop-in paired BF16 Y16 (100% bit-exact 0-diff vs v12!).
//   - DN_Y8_v13:  2-CTA TMA multicast zero-atomic Block-32 MXFP8 (E4M3 + UE8M0) slot output (-520 MB/L, pairs F3-B!).
//   - DN_SUM_v13: 2-CTA TMA multicast L2-band REDG.v4 with B=4, TPU=4 default (512 ch = 16 MiB tile, pairs F3-A!).
// ==============================================================================================================
constexpr int W4_UP13_EPI0 = 0;
constexpr int W4_UP13_EW = 16;
constexpr int W4_UP13_WPROD = 16;
constexpr int W4_UP13_BPROD = 17;
constexpr int W4_UP13_SFPROD = 18;
constexpr int W4_UP13_MMAW = 19;
constexpr int W4_UP13_THREADS = (W4_UP13_MMAW + 1) * 32;  // 20 warps = 640 threads

constexpr int W4_DN13_EPI0 = 0;
constexpr int W4_DN13_EW = 16;
constexpr int W4_DN13_WPROD = 16;
constexpr int W4_DN13_BPROD = 17;
constexpr int W4_DN13_MMAW = 18;
constexpr int W4_DN13_THREADS = (W4_DN13_MMAW + 1) * 32;  // 19 warps = 608 threads
constexpr int UP13_SMEM = UP12_SMEM;                       // 217,088 B (212 KiB exact)
constexpr int DN13_SMEM = DN12_SMEM;                       // 184,320 B (180 KiB exact)

// V16-P3c-MoE UP-v16 bank-staggered epilogue SMEM (+16 B/sub -> 0-conflict inter-sub banks, 16B aligned for LDS.128):
//   epi_q_sm:  4 subs x (2*16*32 + 16 = 1,040 B) = 4,160 B (+64 B vs UP13)
//   epi_sf_sm: 4 subs x (8*8*4 + 4 = 260 u32 = 1,040 B) = 4,160 B (+64 B vs UP13)
constexpr int UP16_EPI_Q_SUB_B = 2 * 16 * 32 + 16;         // 1,040 B (65 x 16 B, 16B aligned)
constexpr int UP16_EPI_Q = 4 * UP16_EPI_Q_SUB_B;           // 4,160 B
constexpr int UP16_EPI_SF_SUB_U32 = 8 * 8 * 4 + 4;         // 260 u32s = 1,040 B (16B aligned)
constexpr int UP16_EPI_SF = 4 * UP16_EPI_SF_SUB_U32 * 4;   // 4,160 B
constexpr int UP16_SMEM = UP4_MAX_ST * W4_BFP4 + UP12_SW * W4_WFP4 + UP12_SW * W4_SFST + UP12_SFB * W4_SFST +
                          UP16_EPI_Q + UP16_EPI_SF;        // 217,216 B (+128 B vs UP13)

static_assert((W4_UP12_EPI0 & 3) == 0 && (W4_DN12_EPI0 & 3) == 0,
              "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
static_assert((W4_UP13_EPI0 & 3) == 0 && (W4_DN13_EPI0 & 3) == 0,
              "tcgen05 TMEM requires V13 EPI warp_id % 4 == quarter");
static_assert(UP13_SMEM == 217088 && UP13_SMEM + 6144 <= 232448, "UP13 smem fits in 227 KiB");
static_assert(UP16_SMEM == 217216 && (UP16_SMEM % 16) == 0 && UP16_SMEM + 6144 <= 232448,
              "UP16 smem exact 217,216 B fits in 227 KiB");

// V18 Track 1 W-Resident Deterministic MoE S2 SMEM (DN18_SWT=4 holds all nt<=4 W2 tiles resident across chunks):
constexpr int DN18_SWT = 4;
constexpr int DN18_SMEM = DN12_SB * DN4_MAX_ST * (W4_BFP4 + W4_SFST) + DN18_SWT * DN4_MAX_ST * (W4_WFP4 + W4_SFST);
static_assert(DN18_SMEM == 221184 && (DN18_SMEM % 16) == 0 && DN18_SMEM + 6144 <= 232448,
              "DN18 smem exact 221,184 B fits in 227 KiB");
static_assert(DN13_SMEM == 184320 && DN13_SMEM + 6144 <= 232448, "DN13 smem fits in 227 KiB");
static_assert(UP4_SMEM == 227328, "UP4 W-resident smem exact 222 KiB ABI");
static_assert(UP4_BRES_SMEM == 212992, "UP4 B-resident smem exact 208 KiB");
static_assert(DN4_SMEM + 4096 <= 232448, "DN4 smem fits in 227 KiB");
static_assert(DN4_SMEM_DYN + 4096 <= 232448, "DN4 dyn smem fits in 227 KiB");
static_assert(UP12_SMEM == 217088 && UP12_SMEM + 6144 <= 232448, "UP12 smem exact 212 KiB");
static_assert(DN12_SMEM == 184320 && DN12_SMEM + 6144 <= 232448, "DN12 smem exact 180 KiB <= 192 KiB");

constexpr float W4_ACT_GS = 4.0f;
constexpr float W4_ACT_INV_GS = 0.25f;
constexpr float W4_ACT_GS_DIV6 = W4_ACT_GS * (1.0f / 6.0f);

// V16.2 Deterministic Q23.40 Fixed-Point int64 constants (exact IEEE powers of 2; 8x sum <= 2^62 < INT64_MAX).
constexpr float L2DET_Q_SCALE = 1099511627776.0f;            // exact 2^40
constexpr float L2DET_Q_INV_SCALE = 1.0f / 1099511627776.0f; // exact 2^-40
constexpr float L2DET_Q_CLAMP = 524288.0f;                   // 2^19/expert -> 8 experts <= 2^22 * 2^40 = 2^62 < INT64_MAX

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

__device__ __forceinline__ uint4 ld_l2_256_hint_v4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L2::256B.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint));
  return v;
}

__device__ __forceinline__ float ld_l2_hint_f32(const void* p, uint64_t hint) {
  float v;
  asm volatile("ld.global.L2::cache_hint.f32 %0, [%1], %2;\n" : "=f"(v) : "l"(p), "l"(hint));
  return v;
}

__device__ __forceinline__ void st_l2_hint_v4_zero(void* p, uint64_t hint) {
  const uint32_t z = 0u;
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(p), "r"(z), "r"(z), "r"(z),
               "r"(z), "l"(hint)
               : "memory");
}

__device__ __forceinline__ void st_cs_u2(void* p, uint32_t x, uint32_t y) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(x), "r"(y) : "memory");
}

__device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
  asm volatile("st.global.cs.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void ld_l2_hint_s64x2(const void* p, uint64_t hint, int64_t& s0, int64_t& s1) {
  asm volatile("ld.global.L2::cache_hint.v2.s64 {%0, %1}, [%2], %3;\n"
               : "=l"(s0), "=l"(s1)
               : "l"(p), "l"(hint)
               : "memory");
}

// Worker-A local Blackwell L2 dirty-line discard helper (zero shared header edits).
__device__ __forceinline__ void v17a_l2_discard_128(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
}

__device__ __forceinline__ uint4 ld_l2_hint_u4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint)
               : "memory");
  return v;
}

__device__ __forceinline__ uint2 ld_l1na_l2_hint_u2(const void* p, uint64_t hint) {
  uint2 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
               : "=r"(v.x), "=r"(v.y)
               : "l"(p), "l"(hint)
               : "memory");
  return v;
}

__device__ __forceinline__ uint4 ld_l1na_l2_hint_u4(const void* p, uint64_t hint) {
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p), "l"(hint)
               : "memory");
  return v;
}

__device__ __forceinline__ float4 ld_l2_hint_f4(const void* p, uint64_t hint) {
  float4 v;
  asm volatile("ld.global.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
               : "l"(p), "l"(hint)
               : "memory");
  return v;
}

__device__ __forceinline__ void st_cs_u4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}

// Bit-exact 0-SMEM warp-SHFL E4M3 reciprocal LUT (0/128 bit mismatches vs W4_INV_E4M3[0..127], 0 LDS, 0 bank conflicts!).
__device__ __forceinline__ void st_l2_hint_u2(void* p, uint32_t x, uint32_t y, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;\n" ::"l"(p), "r"(x), "r"(y), "l"(hint) : "memory");
}

__device__ __forceinline__ void st_l2_hint_u4(void* p, uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t hint) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n"
               ::"l"(p), "r"(a), "r"(b), "r"(c), "r"(d), "l"(hint)
               : "memory");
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

// v12 4-row (2-pair) branchless ILP SwiGLU + NVFP4 quantize for UP-B8 (100% bit-exact to epi_up_fp4_stage!):
//   - Interleaves 2 independent row pairs (i,i+1) & (i+2,i+3) across __expf/__fdividef/shfl to crush short_scoreboard stalls.
//   - Uses SMEM inv_e4m3_sm[128] (16-lane hardware broadcast, 0 LDC c[0x3] constant-cache serialization!).
//   - Packs all 4 rows' q_sm writes into ONE 8-lane STS.32 (lanes 0,4,8,12,16,20,24,28 -> 0 intra & 0 inter-warp conflicts!)
//     and packs all 4 rows' sf8 bytes into ONE single-lane STS.32 into sf_sm_u32[sub][rg][k][q] (0 STS.U8, 0 conflicts!).
template <int COLS>
__device__ __forceinline__ void epi_up_fp4_stage_v12(const uint32_t (&v)[COLS], float alpha, int n0, float ig_mine,
                                                     int lane, int q, int sub, int h, int k, uint8_t* __restrict__ q_sm,
                                                     uint32_t* __restrict__ sf_sm_u32,
                                                     const float* __restrict__ inv_e4m3_sm, float limit) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  const bool hi = lane >= 16;
  const int hi_i = hi ? 1 : 0;
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    // Pair A (rows i, i+1) & Pair B (rows i+2, i+3) interleaved for 2x MUFU/shfl ILP:
    const float g0_a = __uint_as_float(v[i + 0]) * alpha;
    const float g1_a = __uint_as_float(v[i + 1]) * alpha;
    const float g0_b = __uint_as_float(v[i + 2]) * alpha;
    const float g1_b = __uint_as_float(v[i + 3]) * alpha;

    const float o_a = __shfl_xor_sync(FULL, hi ? g0_a : g1_a, 16);
    const float o_b = __shfl_xor_sync(FULL, hi ? g0_b : g1_b, 16);

    const float ig_a = __shfl_sync(FULL, ig_mine, (n0 + i + hi_i) & 31);
    const float ig_b = __shfl_sync(FULL, ig_mine, (n0 + i + 2 + hi_i) & 31);

    float gate_a = (hi ? o_a : g0_a) * ig_a;
    float up_a = (hi ? g1_a : o_a) * ig_a;
    float gate_b = (hi ? o_b : g0_b) * ig_b;
    float up_b = (hi ? g1_b : o_b) * ig_b;

    if (limit > 0.f) {
      gate_a = fminf(gate_a, limit);
      up_a = fminf(fmaxf(up_a, -limit), limit);
      gate_b = fminf(gate_b, limit);
      up_b = fminf(fmaxf(up_b, -limit), limit);
    }

    const float e_a = __expf(-gate_a);
    const float e_b = __expf(-gate_b);
    const float d_a = __fdividef(up_a, __fadd_rn(1.0f, e_a));
    const float d_b = __fdividef(up_b, __fadd_rn(1.0f, e_b));
    const float y_a = __fmul_rn(gate_a, d_a);
    const float y_b = __fmul_rn(gate_b, d_b);

    float amax_a = fabsf(y_a);
    float amax_b = fabsf(y_b);
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 8));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 8));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 4));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 4));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 2));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 2));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 1));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 1));

    const uint32_t sf8_a = cvt_e4m3_byte(amax_a * W4_ACT_GS_DIV6);
    const uint32_t sf8_b = cvt_e4m3_byte(amax_b * W4_ACT_GS_DIV6);
    const float mul_a = inv_e4m3_sm[sf8_a & 127u];
    const float mul_b = inv_e4m3_sm[sf8_b & 127u];
    const float yq_a = y_a * mul_a;
    const float yq_b = y_b * mul_b;

    const float yq_a_hi = __shfl_xor_sync(FULL, yq_a, 1);
    const float yq_b_hi = __shfl_xor_sync(FULL, yq_b, 1);
    const uint32_t b_a = cvt_e2m1x2(yq_a, yq_a_hi);
    const uint32_t b_b = cvt_e2m1x2(yq_b, yq_b_hi);

    const uint32_t b2_a = b_a | (__shfl_down_sync(FULL, b_a, 2) << 8);
    const uint32_t b2_b = b_b | (__shfl_down_sync(FULL, b_b, 2) << 8);
    const uint32_t w0_a = b2_a | (__shfl_down_sync(FULL, b2_a, 4) << 16);
    const uint32_t w0_b = b2_b | (__shfl_down_sync(FULL, b2_b, 4) << 16);

    // Pack both pairs into ONE 8-lane STS.32 (lanes 0,4,8,12,16,20,24,28): 0 intra-warp & 0 inter-warp bank conflicts!
    const uint32_t w0_b_sh = __shfl_up_sync(FULL, w0_b, 4);
    if ((lane & 3) == 0) {
      const int is_b = (lane >> 2) & 1;
      const int r_loc = i + is_b * 2 + hi_i;
      const uint32_t w_store = is_b ? w0_b_sh : w0_a;
      *reinterpret_cast<uint32_t*>(q_sm + r_loc * 32 + q * 8 + ((lane >> 3) & 1) * 4) = w_store;
    }

    // Pack all 4 rows' sf8 into ONE single-lane STS.32 into sf_sm_u32[sub][rg][k][q] (0 STS.U8, 0 bank conflicts!):
    const uint32_t sf8_a1 = __shfl_xor_sync(FULL, sf8_a, 16);
    const uint32_t sf8_b1 = __shfl_xor_sync(FULL, sf8_b, 16);
    if (lane == 0) {
      const uint32_t sf_pack =
          (sf8_a & 0xFFu) | ((sf8_a1 & 0xFFu) << 8) | ((sf8_b & 0xFFu) << 16) | ((sf8_b1 & 0xFFu) << 24);
      const int rg = h * 4 + (i >> 2);
      sf_sm_u32[((sub * 8 + rg) * 8 + k) * 4 + q] = sf_pack;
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

// V16.2 Deterministic Q23.40 Fixed-Point int64 (u64 2's-complement) Coalesced Epilogue:
//   - Eliminates non-associative FP32 `red.relaxed.gpu.global.add.v4.f32` arrival-order BF16 midpoint flips (~2.3K/L).
//   - 2^40 exact power-of-2 scaling (zero mantissa rounding), [-524288, +524288] overflow-proof clamp (8x sum <= 2^62 < INT64_MAX),
//     strict IEEE RNE `cvt.rni.s64.f32`, 100% associative/commutative `red.relaxed.gpu.global.add.u64` -> 0 ULP variance!
//   - Zero 4x4 shuffle transpose (-12 live regs, 0 spills), 100% coalesced 1-row x 32-ch (2 exact 128B L2 lines/warp),
//     and defensive unsigned `(uint32_t)row < (uint32_t)band_rows` bounds guard.
template <int COLS>
__device__ __forceinline__ void epi_down_w4_sum_i64_det(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                        float my_wt, int lane, int ch_base, int band_rows,
                                                        uint64_t* __restrict__ out_u64, int out_stride) {
  const int ch = ch_base + lane;
#pragma unroll
  for (int i = 0; i < COLS; ++i) {
    const int n = n0 + i;
    if (n >= cnt) break;
    const int row = __shfl_sync(FULL, my_row, n & 31);
    const float sc = __shfl_sync(FULL, my_wt, n & 31);
    if (static_cast<uint32_t>(row) < static_cast<uint32_t>(band_rows)) {
      const float val = __uint_as_float(v[i]) * sc;
      const float clamped = fminf(fmaxf(val, -L2DET_Q_CLAMP), L2DET_Q_CLAMP);
      int64_t qv;
      asm("cvt.rni.s64.f32 %0, %1;" : "=l"(qv) : "f"(clamped * L2DET_Q_SCALE));
      uint64_t* const dst = out_u64 + (size_t)row * out_stride + ch;
      asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;\n" ::"l"(dst), "l"(static_cast<uint64_t>(qv))
                   : "memory");
    }
  }
}

// v12 Vectorized 16B Blackwell REDG.E.ADD.F32x4 epilogue (0 SMEM, 0 bar_sync, 4x fewer atomics, 32.0/32B coalesced!):
//   - my_row & my_wt live directly in warp registers (CW=32 -> 1 row/lane, hoisted behind k=0 MMA).
//   - 4-shuffle 4x4 float transpose packs 4 contiguous channels per lane -> 8 lanes x 16B = exact 128B line per row!
template <int COLS>
__device__ __forceinline__ void epi_down_w4_sum_v4(const uint32_t (&v)[COLS], int n0, int cnt, int my_row, float my_wt,
                                                   int lane, int ch_base, float* __restrict__ out_f, int N) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  if (((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_f) & 15u) == 0)) {
    const bool b0 = (lane & 1) != 0;
    const bool b1 = (lane & 2) != 0;
    const int r_in_quad = lane & 3;
    const int ch_off = ch_base + (lane & ~3);
#pragma unroll
    for (int i = 0; i < COLS; i += 4) {
      if (n0 + i >= cnt) break;
      const int base_l = (n0 + i) & 31;
      const float sc0 = __shfl_sync(FULL, my_wt, base_l + 0);
      const float sc1 = __shfl_sync(FULL, my_wt, base_l + 1);
      const float sc2 = __shfl_sync(FULL, my_wt, base_l + 2);
      const float sc3 = __shfl_sync(FULL, my_wt, base_l + 3);
      const float a0 = __uint_as_float(v[i + 0]) * sc0;
      const float a1 = __uint_as_float(v[i + 1]) * sc1;
      const float a2 = __uint_as_float(v[i + 2]) * sc2;
      const float a3 = __uint_as_float(v[i + 3]) * sc3;

      const float p0 = __shfl_xor_sync(FULL, b0 ? a0 : a1, 1);
      const float p2 = __shfl_xor_sync(FULL, b0 ? a2 : a3, 1);
      const float t0 = b0 ? p0 : a0;
      const float t1 = b0 ? a1 : p0;
      const float t2 = b0 ? p2 : a2;
      const float t3 = b0 ? a3 : p2;

      const float q0 = __shfl_xor_sync(FULL, b1 ? t0 : t2, 2);
      const float q1 = __shfl_xor_sync(FULL, b1 ? t1 : t3, 2);
      const float c0 = b1 ? q0 : t0;
      const float c1 = b1 ? q1 : t1;
      const float c2 = b1 ? t2 : q0;
      const float c3 = b1 ? t3 : q1;

      const int row_r = __shfl_sync(FULL, my_row, base_l + r_in_quad);
      if (n0 + i + r_in_quad < cnt) {
        float* const dst = out_f + (size_t)row_r * N + ch_off;
        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"l"(dst), "f"(c0), "f"(c1),
                     "f"(c2), "f"(c3)
                     : "memory");
      }
    }
  } else {
    const int ch = ch_base + lane;
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
      const int n = n0 + i;
      if (n >= cnt) break;
      const int row = __shfl_sync(FULL, my_row, n & 31);
      const float sc = __shfl_sync(FULL, my_wt, n & 31);
      const float val = __uint_as_float(v[i]) * sc;
      asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;\n" ::"l"(out_f + (size_t)row * N + ch), "f"(val)
                   : "memory");
    }
  }
}

// V15.1 Vectorized 8B Blackwell REDG.E.ADD.V2.BF16x2 epilogue (0 SMEM, 0 bar_sync, 0 spills):
//   - Same 4x4 float warp transpose as epi_down_w4_sum_v4 -> 4 contiguous channels/lane packed as 2x bf16x2 (8B).
//   - Halves out_sum DRAM footprint & L2 working set vs FP32 (133.5 MB vs 267 MB at 32K, 8x smaller than y16!),
//     fitting a full TPU=4 (512-col) CG at 32K in ~32 MiB Thor L2 with B=1 (1.0x W_down, 0 weight reload!).
template <int COLS>
__device__ __forceinline__ void epi_down_w4_sum_bf16_v4(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                        float my_wt, int lane, int ch_base,
                                                        __nv_bfloat16* __restrict__ out_bf16, int N) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  if (((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(out_bf16) & 7u) == 0)) {
    const bool b0 = (lane & 1) != 0;
    const bool b1 = (lane & 2) != 0;
    const int r_in_quad = lane & 3;
    const int ch_off = ch_base + (lane & ~3);
#pragma unroll
    for (int i = 0; i < COLS; i += 4) {
      if (n0 + i >= cnt) break;
      const int base_l = (n0 + i) & 31;
      const float sc0 = __shfl_sync(FULL, my_wt, base_l + 0);
      const float sc1 = __shfl_sync(FULL, my_wt, base_l + 1);
      const float sc2 = __shfl_sync(FULL, my_wt, base_l + 2);
      const float sc3 = __shfl_sync(FULL, my_wt, base_l + 3);
      const float a0 = __uint_as_float(v[i + 0]) * sc0;
      const float a1 = __uint_as_float(v[i + 1]) * sc1;
      const float a2 = __uint_as_float(v[i + 2]) * sc2;
      const float a3 = __uint_as_float(v[i + 3]) * sc3;

      const float p0 = __shfl_xor_sync(FULL, b0 ? a0 : a1, 1);
      const float p2 = __shfl_xor_sync(FULL, b0 ? a2 : a3, 1);
      const float t0 = b0 ? p0 : a0;
      const float t1 = b0 ? a1 : p0;
      const float t2 = b0 ? p2 : a2;
      const float t3 = b0 ? a3 : p2;

      const float q0 = __shfl_xor_sync(FULL, b1 ? t0 : t2, 2);
      const float q1 = __shfl_xor_sync(FULL, b1 ? t1 : t3, 2);
      const float c0 = b1 ? q0 : t0;
      const float c1 = b1 ? q1 : t1;
      const float c2 = b1 ? t2 : q0;
      const float c3 = b1 ? t3 : q1;

      const int row_r = __shfl_sync(FULL, my_row, base_l + r_in_quad);
      if (n0 + i + r_in_quad < cnt) {
        __nv_bfloat16* const dst = out_bf16 + (size_t)row_r * N + ch_off;
        uint32_t bf0, bf1;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(c0), "f"(c1));
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(c2), "f"(c3));
        asm volatile("red.relaxed.gpu.global.add.noftz.v2.bf16x2 [%0], {%1, %2};\n" ::"l"(dst), "r"(bf0), "r"(bf1)
                     : "memory");
      }
    }
  } else {
    const int ch = ch_base + lane;
#pragma unroll
    for (int i = 0; i < COLS; ++i) {
      const int n = n0 + i;
      if (n >= cnt) break;
      const int row = __shfl_sync(FULL, my_row, n & 31);
      const float sc = __shfl_sync(FULL, my_wt, n & 31);
      const float val = __uint_as_float(v[i]) * sc;
      const uint16_t bv = __bfloat16_as_ushort(__float2bfloat16_rn(val));
      asm volatile("red.relaxed.gpu.global.add.noftz.bf16 [%0], %1;\n" ::"l"(out_bf16 + (size_t)row * N + ch), "h"(bv)
                   : "memory");
    }
  }
}

// v12 CW=32 paired BF16 Y16 epilogue (1-reg my_mr, 100% bit-exact to epi_down_w4<16, DN_Y16>!).
template <int COLS>
__device__ __forceinline__ void epi_down_w4_y16_cw32(const uint32_t (&v)[COLS], float ascale, int n0, int cnt,
                                                     int my_mr, int lane, int ch, void* __restrict__ out, int N) {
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
    const int pr = __shfl_sync(FULL, my_mr, n & 31);
    const __nv_bfloat162 w = __floats2bfloat162_rn(odd ? o : a0, odd ? a1 : o);
    st_if_cs_b32(row0 + (uint64_t)(uint32_t)pr * rowb, *reinterpret_cast<const uint32_t*>(&w), n < cnt);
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

// ==============================================================================================================
// v12 Track M2: Native Pre-Packed tcgen05 MoE Weight Packing Kernels (4.50 bpw exact, 0 extra bytes vs BLK=576!)
//   - pack_w4_native_impl<true>  (UP):   W_up_fp4 [E, T, 128 ch, nst*128 B] in exact UP SwiGLU half-quarter order
//                                        (q_out = blk*2 + (lane>>4), l_out = part*16 + (lane&15)) UNSWIZZLED for 2D TMA
//                                        SWIZZLE_128B box={128,128} + W_up_sfa [E, T, nst, 2048 B] in exact tcgen05.cp order.
//   - pack_w4_native_impl<false> (DOWN): W_down_fp4 [E, T, 128 ch, nst*128 B] + W_down_sfa [E, T, nst, 2048 B].
//   Grid: (nst, T, E), Block: 128 threads (4 warps: step = warp = 0..3, lane = 0..31).
// ==============================================================================================================
template <bool GATED>
__device__ __forceinline__ void pack_w4_native_impl(const uint8_t* __restrict__ W, uint8_t* __restrict__ W_fp4,
                                                    uint8_t* __restrict__ W_sfa, int E, int KG, int NB) {
#if TF_THOR_TC
  const int st = (int)blockIdx.x;
  const int tile = (int)blockIdx.y;
  const int e = (int)blockIdx.z;
  const int T = GATED ? (NB / 2) : (NB / 4);
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (e >= E || tile >= T || st >= nst) return;

  const int step = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r_in = lane;
  const int j = r_in >> 3, gq = r_in & 7;
  const int s0_off = 512 + (((r_in >> 1) & 3) * 16 + j * 2 + (r_in & 1));
  const int g_base = st * W4_KG_ST;
  const int gc = min(W4_KG_ST, KG - g_base);
  const int g0 = step * 2;
  const size_t row_stride = (size_t)nst * 128u;
  const size_t tile_row0 = ((size_t)e * T + tile) * 128u;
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
    uint8_t* const dst_row = W_fp4 + (tile_row0 + (size_t)r_out) * row_stride + (size_t)st * 128u;

#pragma unroll
    for (int sub = 0; sub < 2; ++sub) {
      const int g = g0 + sub;
      if (g < gc) {
        const uint8_t* blk_ptr;
        if constexpr (GATED) {
          const int blk = q >> 1;
          const int part = q & 1;
          const size_t cb = (size_t)e * NB + tile * 2 + blk;
          blk_ptr = W + ((cb * KG + g_base + g) * 2 + part) * W4_BLK;
        } else {
          const size_t cb = (size_t)e * NB + tile * 4 + q;
          blk_ptr = W + (cb * KG + g_base + g) * W4_BLK;
        }
        const uint32_t* wu = reinterpret_cast<const uint32_t*>(blk_ptr) + gq * 16 + j;
        const uint32_t w0 = __ldg(wu + 0);
        const uint32_t w1 = __ldg(wu + 4);
        const uint32_t w2 = __ldg(wu + 8);
        const uint32_t w3 = __ldg(wu + 12);
        const uint32_t u0 = unpack_k32_word(w0);
        const uint32_t u1 = unpack_k32_word(w1);
        const uint32_t u2 = unpack_k32_word(w2);
        const uint32_t u3 = unpack_k32_word(w3);
        uint4 out_v;
        out_v.x = __byte_perm(u0, u1, 0x5410u);
        out_v.y = __byte_perm(u2, u3, 0x5410u);
        out_v.z = __byte_perm(u0, u1, 0x7632u);
        out_v.w = __byte_perm(u2, u3, 0x7632u);
        // Stored UNSWIZZLED in global memory: 2D TMA SWIZZLE_128B applies (g ^ (r_out & 7)) on SMEM load!
        *reinterpret_cast<uint4*>(dst_row + (size_t)g * 16u) = out_v;
        const uint32_t sc0 = __ldg(blk_ptr + s0_off);
        const uint32_t sc1 = __ldg(blk_ptr + s0_off + 8);
        sf_q[q] |= (sc0 | (sc1 << 8)) << (sub * 16);
      } else {
        *reinterpret_cast<uint4*>(dst_row + (size_t)g * 16u) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }

  uint8_t* const sfa_dst = W_sfa + (((size_t)e * T + tile) * nst + st) * W4_SFST + step * 512 + lane * 16;
  if constexpr (GATED) {
    const bool hi = lane >= 16;
    const uint32_t x0 = __shfl_xor_sync(FULL, hi ? sf_q[0] : sf_q[1], 16);
    const uint32_t x2 = __shfl_xor_sync(FULL, hi ? sf_q[2] : sf_q[3], 16);
    const uint32_t s0 = hi ? x0 : sf_q[0];
    const uint32_t s1 = hi ? sf_q[1] : x0;
    const uint32_t s2 = hi ? x2 : sf_q[2];
    const uint32_t s3 = hi ? sf_q[3] : x2;
    *reinterpret_cast<uint4*>(sfa_dst) = make_uint4(s0, s1, s2, s3);
  } else {
    *reinterpret_cast<uint4*>(sfa_dst) = make_uint4(sf_q[0], sf_q[1], sf_q[2], sf_q[3]);
  }
#else
  __trap();
#endif
}

// ==============================================================================================================
// v12 Track M2: UP-B8 (Persistent B-Resident TPU=8 Native Pre-Packed W4A4 UP, 0 Unpack Warps, 100% bit-exact!)
//   - W0..15 (EPI):   16 warps (EPI0=0 -> warp%4 == q for tcgen05 TMEM!, CW=32, 4-row branchless ILP SwiGLU,
//                     SMEM inv_e4m3_sm[128], 0-conflict 8-lane q_sm + 1-lane STS.32 epi_sf_sm -> 4x4 byte transpose
//                     32.0/32B coalesced out_sf!).
//   - W16 (WPROD):    2D TMA SWIZZLE_128B box={128,128} on W_up_fp4 + 1D TMA bulk on W_up_sfa.
//   - W17..18 (BPROD): gathers X_q ONCE per (expert, chunk) into bmem[8] (128 KiB -> 8x fewer gathers than UP-W1!).
//   - W19 (SFPROD):   32.0/32B paired-lane coalesced XSF loader into sfb_sm[2] (4 KiB).
//   - W20 (MMAW):     tcgen05.cp (SFB on tile==0 only, SFA per stage) + 4 x mma_nvf4_e.
// ==============================================================================================================
template <bool DYN>
__device__ __forceinline__ void body_up_w4a4_v12_impl(
    const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
    const CUtensorMap* tmx_fp4, const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int TPU = UP12_TPU;
  constexpr int CW = W4_N / 4;  // 32 cols/epilogue warp (16 epilogue warps = 4 quarters x 4 subs)
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * UP4_MAX_ST + 2 * UP12_SFB + 2 * UP12_SW + 2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int xrows_b[W4_N];
  __shared__ int xrows_sf[W4_N];
  __shared__ __align__(16) float epi_ig_sm[W4_N];
  __shared__ __align__(16) float inv_e4m3_sm[128];
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                                     // 128 KiB (8 x 16 KiB)
  uint8_t* wfp4 = bmem + UP4_MAX_ST * W4_BFP4;                              //  64 KiB (4 x 16 KiB)
  uint8_t* sfa_sm = wfp4 + UP12_SW * W4_WFP4;                               //   8 KiB (4 x  2 KiB)
  uint8_t* sfb_sm = sfa_sm + UP12_SW * W4_SFST;                             //   4 KiB (2 x  2 KiB)
  uint8_t* epi_q_sm = sfb_sm + UP12_SFB * W4_SFST;                          //   4 KiB (4 subs x 2 bufs x 16 rows x 32 B)
  uint32_t* epi_sf_sm = reinterpret_cast<uint32_t*>(epi_q_sm + UP12_EPI_Q); //   4 KiB (4 subs x 8 rg x 8 tiles x 4 q x 4 B)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_MAX_ST;
  const uint32_t sffull = bempty + 8 * UP4_MAX_ST;
  const uint32_t sfempty = sffull + 8 * UP12_SFB;
  const uint32_t wfull = sfempty + 8 * UP12_SFB;
  const uint32_t wempty = wfull + 8 * UP12_SW;
  const uint32_t dfull = wempty + 8 * UP12_SW;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > UP4_MAX_ST) return;

  if (threadIdx.x < 128) inv_e4m3_sm[threadIdx.x] = W4_INV_E4M3[threadIdx.x];
  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_MAX_ST; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SFB; ++i) {
      bar_init(sffull + 8 * i, 1);
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 1);
    }
    for (int i = 0; i < UP4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_UP12_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_UP12_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;            // 256 cols (2 x 128)
  const uint32_t tsfb_base = tb + 256;    // 128 cols (8 x 16)
  const uint32_t tsfa_base = tb + 384;    //  64 cols (4 x 16) -> total 448 <= 512 cols!

  if (warp == W4_UP12_WPROD) {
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
            const int w_row0 = (im.e * T + tile) * 128;
            const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % UP12_SW;
              bar_wait(wempty + 8 * wslot, ((ih / UP12_SW) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              bar_expect(fb, (uint32_t)(W4_WFP4 + W4_SFST));
              tma2d_hint4(su32(wfp4 + wslot * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, pol);
              bulk(su32(sfa_sm + wslot * W4_SFST), W_sfa + (sfa_tile_off + st) * W4_SFST, (uint32_t)W4_SFST, fb, pol);
            }
          }
        }
      }
    }
  } else if (warp == W4_UP12_BPROD) {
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
        __syncwarp();
        for (int n = lane; n < c_cnt; n += 32) {
          xrows_b[n] = div_slots(__ldg(members + c_first + n), slots);
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
        if (lane < ng) {
#pragma unroll
          for (int i = 0; i < 4; ++i) r[i] = xrows_b[min(4 * lane + i, c_cnt - 1)];
        }
        const uint32_t bytes = (uint32_t)ng * 512u;
        const uint32_t epar = (ch_idx & 1) ^ 1;
        for (int st = 0; st < nst; ++st) {
          bar_wait(bempty + 8 * st, epar);
          if (lane == 0) bar_expect(bfull + 8 * st, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + st * W4_BFP4) + (uint32_t)lane * 512u;
            gather4(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st);
          }
        }
      }
    }
  } else if (warp == W4_UP12_SFPROD) {
    int bi = 0, seq = 0;
    const bool pair_32b = ((sf_stride & 31) == 0) && ((nst & 1) == 0);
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
        __syncwarp();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int idx = g * 32 + lane;
          xrows_sf[idx] = (idx < c_cnt) ? div_slots(__ldg(members + c_first + idx), slots) : -1;
        }
        __syncwarp();
        if (pair_32b) {
          // 32.0/32B coalesced paired-lane XSF loader: adjacent lanes (2j, 2j+1) fetch consecutive stages (st, st+1)
          // of the SAME token row = exact 1 full 32B sector per pair, eliminating ~1.05M excessive L2 sectors!
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm;
          uint8_t* const sdst1 = sfb_sm + W4_SFST;
          for (int st = 0; st < nst; st += 2, bi += 2) {
            const uint32_t epar = ((bi >> 1) & 1) ^ 1;
            bar_wait(sfempty + 0, epar);
            bar_wait(sfempty + 8, epar);
#pragma unroll 1
            for (int p_hi = 0; p_hi < 2; ++p_hi) {
              const int row_in_q = p_hi * 16 + j;
              uint4 sv[4];
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int r = xrows_sf[g * 32 + row_in_q];
                sv[g] = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)r * sf_stride + (st + half) * 16))
                                 : make_uint4(0u, 0u, 0u, 0u);
              }
              if (half == 0) {
                *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
                *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
                *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
                *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
              }
              __syncwarp();
              if (half != 0) {
                *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
                *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
                *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
                *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
              }
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(sffull + 0);
              bar_arrive(sffull + 8);
            }
          }
        } else {
          for (int st = 0; st < nst; ++st, ++bi) {
            const int sfslot = bi & 1;
            bar_wait(sfempty + 8 * sfslot, ((bi >> 1) & 1) ^ 1);
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int r = xrows_sf[g * 32 + lane];
              sv[g] = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)r * sf_stride + st * 16))
                               : make_uint4(0u, 0u, 0u, 0u);
            }
            uint8_t* const sdst = sfb_sm + sfslot * W4_SFST;
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(sffull + 8 * sfslot);
          }
        }
      }
    }
  } else if (warp == W4_UP12_MMAW) {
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
            const int wslot = ih % UP12_SW;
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
            bar_wait(wfull + 8 * wslot, (ih / UP12_SW) & 1);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + wslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + wslot * 16;
            const uint32_t tsfb = tsfb_base + st * 16;
            const uint32_t as = su32(wfp4 + wslot * W4_WFP4);
            const uint32_t bs = su32(bmem + st * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
            commit_e(wempty + 8 * wslot);
            if (k + 1 == nt) commit_e(bempty + 8 * st);
          }
          commit_e(dfull + 8 * db);
        }
      }
    }
  } else {
    // W0..15 (EPI): 16 warps (warp%4 == q for tcgen05 TMEM!), 4 subs x 32 rows/sub!
    const int w = warp - W4_UP12_EPI0, q = w & 3, sub = w >> 2;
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
        if (c0 < nm && q == 0) {
          const int idx = c0 + lane;
          epi_ig_sm[idx] = (idx < c_cnt) ? __ldg(XINVGS + div_slots(__ldg(members + c_first + idx), slots)) : 0.0f;
        }
        float ig_mine = 0.0f;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            if (k == 0) {
              bar_sync_sub4(sub);
              ig_mine = epi_ig_sm[c0 + lane];
            }
            const int tile = t0 + k;
#pragma unroll 1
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
                epi_up_fp4_stage_v12<16>(v, alpha, n0, ig_mine, lane, q, sub, h, k, q_sm, epi_sf_sm, inv_e4m3_sm,
                                         limit);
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
                }
                qbuf ^= 1;
              }
            }
            if (k + 1 == nt) {
              bar_sync_sub4(sub);
              // All 4 q warps flush 2 row-groups (8 rows) each via 0-conflict LDS.32 + 4x4 byte transpose -> 32.0/32B STG!
#pragma unroll
              for (int rgi = 0; rgi < 2; ++rgi) {
                const int rg = q * 2 + rgi;
                const int r_base = c0 + 4 * rg;
                if (r_base < c_cnt) {
                  const uint32_t w_in = epi_sf_sm[(sub * 8 + rg) * 32 + lane];
                  const uint32_t p1 = __shfl_xor_sync(FULL, w_in, 1);
                  const uint32_t t1 = (lane & 1) ? __byte_perm(p1, w_in, 0x7362u) : __byte_perm(w_in, p1, 0x5140u);
                  const uint32_t p2 = __shfl_xor_sync(FULL, t1, 2);
                  const uint32_t t2 = (lane & 2) ? __byte_perm(p2, t1, 0x7632u) : __byte_perm(t1, p2, 0x5410u);
                  const int r_out = lane >> 3;
                  const int k_out = lane & 7;
                  const int src_q = ((r_out & 1) << 1) | (r_out >> 1);
                  const uint32_t sf_word = __shfl_sync(FULL, t2, k_out * 4 + src_q);
                  const int r_local = r_base + r_out;
                  if (r_local < c_cnt && k_out < nt) {
                    void* dst_sf = out_sf + (size_t)(c_first + r_local) * sf_stride_out + (size_t)(t0 + k_out) * 4;
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sf_word) : "memory");
                  }
                }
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
  }
  tc_before();
  __syncthreads();
  if (warp == W4_UP12_MMAW) {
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
// v12 Track M2: Token-Banded Worklist Builder (1 CTA, 512 threads, < 3 us!)
//   Coalesces each expert's contiguous sorted members range [e_first[e], e_end[e]), binary-searches exact token
//   band boundaries {0, M/B, 2M/B, ..., M} * slots, and emits deterministic sorted int4 {e, first, cnt, band}
//   items compacted per band into band_items + band_offs[num_bands + 1].
// ==============================================================================================================
__device__ __forceinline__ void moe_band_bounds_impl(const int* __restrict__ items, const int* __restrict__ counts,
                                                     const int* __restrict__ members, int n_items, int E, int M,
                                                     int slots, int skip, int num_bands, int band_tile,
                                                     int max_band_items, int* __restrict__ band_items,
                                                     int* __restrict__ band_offs) {
  __shared__ int e_first[DN12_MAX_E];
  __shared__ int e_end[DN12_MAX_E];
  __shared__ int wsum[16];
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;

  if (tid < DN12_MAX_E) {
    e_first[tid] = 0x7fffffff;
    e_end[tid] = 0;
  }
  __syncthreads();

  const int nb = max(1, min(num_bands, DN12_MAX_BANDS));
  const int e_cap = min(E, DN12_MAX_E);
  const int ni = min(n_items, __ldg(counts));
  for (int it = tid; it < ni; it += 512) {
    const int e = __ldg(items + 3 * it);
    const int first = __ldg(items + 3 * it + 1);
    const int cnt = __ldg(items + 3 * it + 2);
    if (e >= 0 && e < e_cap && e != skip && cnt > 0) {
      atomicMin(&e_first[e], first);
      atomicMax(&e_end[e], first + cnt);
    }
  }
  __syncthreads();

  const int ef = (tid < e_cap) ? e_first[tid] : 0;
  const int ee = (tid < e_cap) ? e_end[tid] : 0;
  const bool active = (tid < e_cap && ef < ee);
  int pos = ef;
  int global_off = 0;
  if (tid == 0) band_offs[0] = 0;

  for (int b = 0; b < nb; ++b) {
    int next_pos = pos;
    if (active) {
      if (b + 1 == nb) {
        next_pos = ee;
      } else {
        const int p_hi = (int)(((int64_t)(b + 1) * M) / nb) * slots;
        int lo = pos, hi = ee;
        while (lo < hi) {
          const int mid = lo + ((hi - lo) >> 1);
          if (__ldg(members + mid) < p_hi)
            lo = mid + 1;
          else
            hi = mid;
        }
        next_pos = lo;
      }
    }
    const int cnt = active ? (next_pos - pos) : 0;
    const int n_sub = (cnt > 0) ? ((band_tile > 0) ? (cnt + band_tile - 1) / band_tile : 1) : 0;

    int a = n_sub;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const int ua = __shfl_up_sync(0xffffffffu, a, off);
      if (lane >= off) a += ua;
    }
    if (lane == 31) wsum[warp] = a;
    __syncthreads();
    if (warp == 0) {
      int v = (lane < 16) ? wsum[lane] : 0;
#pragma unroll
      for (int off = 1; off < 16; off <<= 1) {
        const int uv = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += uv;
      }
      if (lane < 16) wsum[lane] = v;
    }
    __syncthreads();

    const int ioff = (warp ? wsum[warp - 1] : 0) + a - n_sub;
    const int b_total = wsum[15];
    for (int j = 0; j < n_sub; ++j) {
      const int out_idx = global_off + ioff + j;
      if (out_idx < max_band_items) {
        const int sub_first = pos + (band_tile > 0 ? j * band_tile : 0);
        const int sub_cnt = (band_tile > 0) ? min(band_tile, next_pos - sub_first) : cnt;
        *reinterpret_cast<int4*>(band_items + (size_t)out_idx * 4) = make_int4(tid, sub_first, sub_cnt, b);
      }
    }
    global_off += b_total;
    if (tid == 0) band_offs[b + 1] = min(global_off, max_band_items);
    pos = next_pos;
    __syncthreads();
  }
}

#if TF_THOR_TC
struct BandUnit {
  Item im;
  int t0, nt, band;
};

// V15-P1: Double-buffered lock-free grid epoch barrier using dyn_ctr[0..4] (dyn_ctr is 256 B = 64 int32s).
//   - dyn_ctr[0]: work counter for even active_epoch (0, 2, 4, ...)
//   - dyn_ctr[3]: work counter for odd  active_epoch (1, 3, 5, ...)
//   - dyn_ctr[2]: monotonic epoch arrival counter across n_workers leaders (gridDim.x for 1-CTA, n_cl for 2-CTA)
//   - dyn_ctr[4]: monotonic epoch release generation (release/acquire GPU scope)
//   - dyn_ctr[1]: finished-CTA counter (same slot as finish_dyn_ctr)
// Guarantees ALL SMs/clusters finish claiming epoch `e` (band, cg) before ANY SM/cluster enters epoch `e + 1`,
// keeping the active L2 working set strictly bounded (<= 26 MiB < 32 MiB Thor L2) with zero host launch gaps.
__device__ __forceinline__ void grid_epoch_barrier_v15(int* __restrict__ dyn_ctr, int active_epoch, int n_workers) {
  const int cur_slot = (active_epoch & 1) ? 3 : 0;
  if (n_workers <= 1) {
    dyn_ctr[cur_slot] = 0;
    return;
  }
  const uint32_t target_gen = (uint32_t)(active_epoch + 1);
  asm volatile("fence.sc.gpu;\n" ::: "memory");
  const uint32_t prev = atomicAdd(reinterpret_cast<uint32_t*>(&dyn_ctr[2]), 1u);
  if (prev + 1u == target_gen * (uint32_t)n_workers) {
    asm volatile("fence.sc.gpu;\n" ::: "memory");
    asm volatile("st.relaxed.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[cur_slot]) : "memory");
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(&dyn_ctr[4]), "r"(target_gen) : "memory");
  } else {
    uint32_t g = 0u;
    do {
      asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(g) : "l"(&dyn_ctr[4]) : "memory");
    } while (g < target_gen);
  }
}

__device__ __forceinline__ void finish_dyn_ctr_v162(int* __restrict__ dyn_ctr) {
  if (dyn_ctr && threadIdx.x == 0) {
    asm volatile("fence.sc.gpu;\n" ::: "memory");
    if (atomicAdd(&dyn_ctr[1], 1) == (int)gridDim.x - 1) {
      asm volatile("fence.sc.gpu;\n" ::: "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[0]) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[1]) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[2]) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[3]) : "memory");
      asm volatile("st.release.gpu.global.u32 [%0], 0;\n" ::"l"(&dyn_ctr[4]) : "memory");
      asm volatile("fence.sc.gpu;\n" ::: "memory");
    }
  }
}

__device__ __forceinline__ void finish_dyn_ctr_v15(int* __restrict__ dyn_ctr) {
  if (dyn_ctr && threadIdx.x == 0) {
    asm volatile("fence.sc.gpu;\n" ::: "memory");
    if (atomicAdd(&dyn_ctr[1], 1) == (int)gridDim.x - 1) {
      asm volatile("fence.sc.gpu;\n" ::: "memory");
      dyn_ctr[0] = 0;
      dyn_ctr[1] = 0;
      dyn_ctr[2] = 0;
      dyn_ctr[3] = 0;
      dyn_ctr[4] = 0;
      asm volatile("fence.sc.gpu;\n" ::: "memory");
    }
  }
}
#endif

// ==============================================================================================================
// V15-P1: Epoch-Synchronized L2-Fit Band-Outer DN_SUM (B=4, TPU=2 -> 18 MiB act[band] + 8 MiB out_sum[band,cg] =
//         26 MiB < 32 MiB Thor L2; 1x act_q DRAM read + 0 Y16 bounce; snake expert order; zero host wave gaps!).
//   - Default (`tpu_override < 100`): band-outer, cg-inner. `act_q[band]` stays L2::evict_last across cg=0..TU-2
//     whenever (act_band + out_band <= 28 MiB), dropping cleanly on final cg=TU-1; `W_down` streams evict_first on
//     final chunk so it never evicts `act[band]` or `out_sum[band,cg]`.
//   - Sweep hook (`tpu_override >= 100`): cg-outer, band-inner with `tpu = tpu_override - 100` (e.g. TPU=101 ->
//     cg-outer 128-col = 9 MiB W_down + 16 MiB out_sum @ B=1, or 9 + 4 MiB @ B=4) for zero-recompile Thor A/B!
//   - Grid-wide lock-free epoch barrier (`grid_epoch_barrier_v15`) prevents fast CTAs from drifting into the next
//     (band, cg) and thrashing L2 (fixing Window #10's 32K regression).
// ==============================================================================================================
template <bool DYN>
__device__ __forceinline__ void body_down_w4a4_sum_v12_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
    const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, int slots,
    float* __restrict__ out_sum, int M_rows, int N, int num_bands, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only) {
#if TF_THOR_TC
  constexpr int CW = W4_N / 4;  // 32 rows/epilogue warp (16 epilogue warps = 4 quarters x 4 subs)
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                               //  64 KiB (2 x 2 x 16 KiB)
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;              //  96 KiB (3 x 2 x 16 KiB)
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;           //  12 KiB (3 x 2 x  2 KiB)
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;         //   8 KiB (2 x 2 x  2 KiB)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const bool cg_outer = (tpu_override >= 100);
  const int raw_tpu = cg_outer ? (tpu_override - 100) : tpu_override;
  int tpu = (raw_tpu > 0) ? raw_tpu : DN12_TPU_DEFAULT;
  if (tpu > T) tpu = T;
  const int TU = (T + tpu - 1) / tpu;
  const int nb_eff = max(1, min(num_bands, DN12_MAX_BANDS));
  const int b_start = (band_only >= 0) ? band_only : 0;
  const int nb_run = (band_only >= 0) ? ((band_only < nb_eff) ? 1 : 0) : nb_eff;
  const int cg_start = (cg_only >= 0) ? cg_only : 0;
  const int num_cgs = (cg_only >= 0) ? ((cg_only < TU) ? 1 : 0) : TU;
  const int n_epochs = nb_run * num_cgs;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  // L2 residency budget check (32 MiB Thor L2, 4 MiB headroom for W_down streaming & page tables):
  //   act_band_bytes = ceil(M / nb_eff) * max(1, slots - 1) * (KG * 18 B)  (16 B FP4 + 2 B SF per k32)
  //   out_band_bytes = ceil(M / nb_eff) * (tpu * 128) * 4 B
  const size_t tok_per_band = (size_t)((max(1, M_rows) + nb_eff - 1) / nb_eff);
  const size_t act_band_bytes = tok_per_band * (size_t)max(1, slots - 1) * (size_t)KG * 18ull;
  const size_t out_band_bytes = tok_per_band * (size_t)(tpu * 128) * 4ull;
  const bool act_fits_l2 = (act_band_bytes + out_band_bytes) <= (28ull << 20);

  auto decode_unit = [&](int u, BandUnit& un_, int& cg_rel_out) -> bool {
    cg_rel_out = u >> 20;
    const int item_idx = u & 0xFFFFF;
    const int cg = cg_start + cg_rel_out;
    const int4 raw = __ldg(reinterpret_cast<const int4*>(band_items) + item_idx);
    un_.im.e = raw.x;
    un_.im.first = raw.y;
    un_.im.cnt = raw.z;
    un_.band = raw.w;
    un_.t0 = cg * tpu;
    un_.nt = min(tpu, T - un_.t0);
    return un_.im.cnt > 0;
  };

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN12_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN12_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;          // 384 cols (3 x 128)
  const uint32_t tsfb_base = tb + 384;  //  64 cols (2 x 2 x 16)
  const uint32_t tsfa_base = tb + 448;  //  64 cols (2 x 2 x 16) -> 512 exact!

  if (warp == W4_DN12_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0, active_epoch = 0;
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b);
        const int hi = __ldg(band_offs + b + 1);
        const int cnt_b = max(0, hi - lo);
        if (cnt_b == 0) continue;
        const int cur_slot = (active_epoch & 1) ? 3 : 0;
        const bool keep_w_across_bands = cg_outer && (b_rel + 1 < nb_run);
        int s_static = (int)blockIdx.x;
        for (;;) {
          int iu;
          if constexpr (DYN) {
            iu = atomicAdd(&dyn_ctr[cur_slot], 1);
          } else {
            iu = s_static;
            s_static += (int)gridDim.x;
          }
          if (iu >= cnt_b) break;
          // Sawtooth / snake traversal across alternating epochs keeps boundary experts hot in L2!
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          const int u = (cg_rel << 20) | item_idx;
          BandUnit un_;
          int cg_rel_unused;
          if (!decode_unit(u, un_, cg_rel_unused)) continue;
          if constexpr (DYN) push_dyn_u<UQ>(u_ring, ufull, seq, u);
          const Item im = un_.im;
          const int t0 = un_.t0, nt = un_.nt;
          const int nchunks = (im.cnt + W4_N - 1) / W4_N;
          for (int c = 0; c < nchunks; ++c) {
            const uint64_t pol = (keep_w_across_bands || c + 1 < nchunks) ? pol_keep : pol_drop;
            for (int k = 0; k < nt; ++k, ++ih_tile) {
              const int wslot = ih_tile % DN12_SWT;
              bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const int tile = t0 + k;
              const int w_row0 = (im.e * T + tile) * 128;
              const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
              bar_expect(fb, (uint32_t)(nst * (W4_WFP4 + W4_SFST)));
              for (int st = 0; st < nst; ++st) {
                tma2d_hint4(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, pol);
              }
              bulk(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                   (uint32_t)(nst * W4_SFST), fb, pol);
            }
          }
        }
        if constexpr (DYN) {
          if (ep + 1 < n_epochs) grid_epoch_barrier_v15(dyn_ctr, active_epoch, (int)gridDim.x);
        }
        ++active_epoch;
      }
      if constexpr (DYN) push_dyn_u<UQ>(u_ring, ufull, seq, -1);
    }
  } else if (warp == W4_DN12_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    auto do_bprod_unit = [&](int u) {
      BandUnit un_;
      int cg_rel = 0;
      if (!decode_unit(u, un_, cg_rel)) return;
      const bool keep_act = (!cg_outer) && act_fits_l2 && (cg_rel + 1 < num_cgs);
      const uint64_t pol_act = keep_act ? pol_keep : pol_drop;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          // 32.0/32B coalesced 512B/load XSF (adjacent lanes fetch st=0 & st=1 of each contiguous row -> 0 excess sectors!)
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm + (bslot * DN4_MAX_ST + 0) * W4_SFST;
          uint8_t* const sdst1 = sfb_sm + (bslot * DN4_MAX_ST + 1) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * 32 + half * 16))
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            if (half == 0) {
              *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
            __syncwarp();
            if (half != 0) {
              *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
          }
        } else {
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
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_bprod_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = (int)blockIdx.x; iu < cnt_b; iu += (int)gridDim.x) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_bprod_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  } else if (warp == W4_DN12_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    auto do_mma_unit = [&](int u) {
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) return;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN12_SB;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          const int tbank = ih_tile & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((ih_tile >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(wempty + 8 * wslot);
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_mma_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = (int)blockIdx.x; iu < cnt_b; iu += (int)gridDim.x) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_mma_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  } else {
    // W0..15 (EPI): 16 warps (warp%4 == q for tcgen05 TMEM!), 0 SMEM, 0 bar_sync, vectorized REDG.E.ADD.F32x4!
    const int w = warp - W4_DN12_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    auto do_epi_unit = [&](int u) {
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) return;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale = alpha * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_row = 0;
        float my_wt = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int p = __ldg(members + c_first + idx);
            my_row = div_slots(p, slots);
            my_wt = __ldg(wts + p) * ascale;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = (t0 + k) * 128 + q * 32;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              epi_down_w4_sum_v4<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt, lane, ch_base, out_sum, N);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_epi_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = (int)blockIdx.x; iu < cnt_b; iu += (int)gridDim.x) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_epi_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == W4_DN12_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  if constexpr (DYN) finish_dyn_ctr_v15(dyn_ctr);
#else
  __trap();
#endif
}

// ==============================================================================================================
// v12 Track M2: Native Pre-Packed DN_Y16 Fast Path (0 Unpack Warps, TPU=8, 2D TMA act_q + W_down_fp4, 16 EPI!)
//   100% bit-exact paired BF16 Y16 output vs v11 tf_thor_down_w4a4_16_dyn for direct silicon comparison of
//   (DN_Y16_v12 + HC_moe16) vs (DN_SUM_v12 + HC_moe_sum).
// ==============================================================================================================
template <bool DYN>
__device__ __forceinline__ void body_down_w4a4_y16_v12_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N, int skip,
    int n_items, const CUtensorMap* tmx_fp4, const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  constexpr int TPU = DN4_TPU;  // 8 tiles = 1024 ch/CTA (exact match to v11 DN_Y16!)
  constexpr int CW = W4_N / 4;  // 32 rows/epilogue warp (16 epilogue warps = 4 quarters x 4 subs)
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                               //  64 KiB (2 x 2 x 16 KiB)
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;              //  96 KiB (3 x 2 x 16 KiB)
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;           //  12 KiB (3 x 2 x  2 KiB)
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;         //   8 KiB (2 x 2 x  2 KiB)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 1);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN12_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN12_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;          // 384 cols (3 x 128)
  const uint32_t tsfb_base = tb + 384;  //  64 cols (2 x 2 x 16)
  const uint32_t tsfa_base = tb + 448;  //  64 cols (2 x 2 x 16) -> 512 exact!

  if (warp == W4_DN12_WPROD) {
    if (lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0;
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
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
            const uint32_t fb = wfull + 8 * wslot;
            const int tile = t0 + k;
            const int w_row0 = (im.e * T + tile) * 128;
            const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
            bar_expect(fb, (uint32_t)(nst * (W4_WFP4 + W4_SFST)));
            for (int st = 0; st < nst; ++st) {
              tma2d_hint4(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, pol);
            }
            bulk(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                 (uint32_t)(nst * W4_SFST), fb, pol);
          }
        }
      }
    }
  } else if (warp == W4_DN12_BPROD) {
    const uint64_t pol_act = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm + (bslot * DN4_MAX_ST + 0) * W4_SFST;
          uint8_t* const sdst1 = sfb_sm + (bslot * DN4_MAX_ST + 1) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * 32 + half * 16))
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            if (half == 0) {
              *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
            __syncwarp();
            if (half != 0) {
              *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
          }
        } else {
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
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
      }
    }
  } else if (warp == W4_DN12_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c, ++ch_idx) {
        const int bslot = ch_idx % DN12_SB;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          const int tbank = ih_tile & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((ih_tile >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(wempty + 8 * wslot);
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
      }
    }
  } else {
    // W0..15 (EPI): 16 warps (warp%4 == q for tcgen05 TMEM!), paired BF16 Y16 streaming stores!
    const int w = warp - W4_DN12_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (int)(blockIdx.x + (seq++) * gridDim.x);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float ascale = __ldg(scale + im.e) * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + W4_N - 1) / W4_N;
      for (int c = 0; c < nchunks; ++c) {
        const int c_first = im.first + c * W4_N;
        const int c_cnt = min(W4_N, im.cnt - c * W4_N);
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_mr = 0;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) my_mr = __ldg(members + c_first + idx);
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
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
              epi_down_w4_y16_cw32<16>(v, ascale, c0 + 16 * h, c_cnt, my_mr, lane, ch, out, N);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  }
  tc_before();
  __syncthreads();
  if (warp == W4_DN12_MMAW) {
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
// v13 Track V13-F4: sm_110a 2-CTA Cluster TMA Multicast Helpers & Kernels (__cluster_dims__(2, 1, 1))
// ==============================================================================================================
#if TF_THOR_TC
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

__device__ __forceinline__ void bar_arrive_cluster(uint32_t b) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];\n" ::"r"(b) : "memory");
}

__device__ __forceinline__ void st_cluster_s32(uint32_t dst, int val) {
  asm volatile("st.relaxed.cluster.shared::cluster.s32 [%0], %1;\n" ::"r"(dst), "r"(val) : "memory");
}

__device__ __forceinline__ void tma2d_mcast(uint32_t dst, const void* m, int x, int y, uint32_t b, uint16_t cta_mask,
                                            uint64_t policy) {
  asm volatile(
      "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
      "[%0], [%1, {%2, %3}], [%4], %5, %6;\n" ::"r"(dst),
      "l"(m), "r"(x), "r"(y), "r"(b), "h"(cta_mask), "l"(policy)
      : "memory");
}

__device__ __forceinline__ void bulk_mcast(uint32_t dst, const void* src, uint32_t bytes, uint32_t b, uint16_t cta_mask,
                                           uint64_t policy) {
  asm volatile(
      "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint "
      "[%0], [%1], %2, [%3], %4, %5;\n" ::"r"(dst),
      "l"(src), "r"(bytes), "r"(b), "h"(cta_mask), "l"(policy)
      : "memory");
}

template <int UQ>
__device__ __forceinline__ void push_dyn_u_cluster(int* __restrict__ u_ring, uint32_t ufull, int& seq, int u) {
  const int idx = seq & (UQ - 1);
  const uint32_t rslot = su32(&u_ring[idx]);
  const uint32_t bslot = ufull + 8 * idx;
  st_cluster_s32(mapa_u32(rslot, 0u), u);
  st_cluster_s32(mapa_u32(rslot, 1u), u);
  asm volatile("fence.sc.cluster;\n" ::: "memory");
  bar_arrive_cluster(mapa_u32(bslot, 0u));
  bar_arrive_cluster(mapa_u32(bslot, 1u));
  ++seq;
}

// V16.2 Race-Free Bounded Cluster Ring Push/Pop (adds `uempty` backpressure so WPROD can NEVER lap UQ=64 ahead of
// lagging CTA 1 EPI/BPROD warps on small `im.cnt <= 31` items or multi-epoch runs!).
template <int UQ>
__device__ __forceinline__ void push_dyn_u_cluster_safe(int* __restrict__ u_ring, uint32_t ufull, uint32_t uempty,
                                                        int& seq, int u) {
  const int idx = seq & (UQ - 1);
  bar_wait(uempty + 8 * idx, ((seq / UQ) & 1) ^ 1);
  const uint32_t rslot = su32(&u_ring[idx]);
  const uint32_t bslot = ufull + 8 * idx;
  st_cluster_s32(mapa_u32(rslot, 0u), u);
  st_cluster_s32(mapa_u32(rslot, 1u), u);
  asm volatile("fence.sc.cluster;\n" ::: "memory");
  bar_arrive_cluster(mapa_u32(bslot, 0u));
  bar_arrive_cluster(mapa_u32(bslot, 1u));
  ++seq;
}

template <int UQ>
__device__ __forceinline__ int next_dyn_u_safe(const int* __restrict__ u_ring, uint32_t ufull, uint32_t uempty,
                                               int& seq, int lane) {
  const int idx = seq & (UQ - 1);
  bar_wait(ufull + 8 * idx, (seq / UQ) & 1);
  const int u = u_ring[idx];
  __syncwarp();
  if (lane == 0) bar_arrive_cluster(mapa_u32(uempty + 8 * idx, 0u));
  ++seq;
  return u;
}

// Balanced 256-token cluster chunk partition across CTA 0 and CTA 1 (keeps BOTH SMs active even at M=4K!).
__device__ __forceinline__ void cluster_chunk_split(int im_first, int im_cnt, int c, uint32_t cta, int& c_first,
                                                    int& c_cnt) {
  const int base = im_first + (c << 8);
  const int rem = min(256, im_cnt - (c << 8));
  int half0;
  if (rem > 128) {
    half0 = 128;
  } else if (rem >= 32) {
    half0 = min(128, (((rem + 1) >> 1) + 15) & ~15);
  } else {
    half0 = rem;
  }
  c_first = (cta == 0u) ? base : (base + half0);
  c_cnt = (cta == 0u) ? half0 : (rem - half0);
}

// V13/V16 0-bank-conflict SwiGLU + NVFP4 epilogue stage:
//   - Only lane 0 & lane 16 read inv_e4m3_sm[sf8 & 127u] (16x fewer SMEM reads, 0 bank conflicts!) and broadcast via shfl.
//   - SF_SUB_U32 == 256 (V13 exact) or UP16_EPI_SF_SUB_U32 == 260 (V16 bank-staggered across 4 SM sub-partitions).
//   - Exact bit-for-bit parity with epi_up_fp4_stage_v12.
template <int COLS, int SF_SUB_U32 = 256>
__device__ __forceinline__ void epi_up_fp4_stage_v13(const uint32_t (&v)[COLS], float alpha, int n0, float ig_mine,
                                                     int lane, int q, int sub, int h, int k, uint8_t* __restrict__ q_sm,
                                                     uint32_t* __restrict__ sf_sm_u32,
                                                     const float* __restrict__ inv_e4m3_sm, float limit) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  const bool hi = lane >= 16;
  const int hi_i = hi ? 1 : 0;
  const int src_bcast = hi ? 16 : 0;
  const bool is_rep = (lane & 15) == 0;
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    const float g0_a = __uint_as_float(v[i + 0]) * alpha;
    const float g1_a = __uint_as_float(v[i + 1]) * alpha;
    const float g0_b = __uint_as_float(v[i + 2]) * alpha;
    const float g1_b = __uint_as_float(v[i + 3]) * alpha;

    const float o_a = __shfl_xor_sync(FULL, hi ? g0_a : g1_a, 16);
    const float o_b = __shfl_xor_sync(FULL, hi ? g0_b : g1_b, 16);

    const float ig_a = __shfl_sync(FULL, ig_mine, (n0 + i + hi_i) & 31);
    const float ig_b = __shfl_sync(FULL, ig_mine, (n0 + i + 2 + hi_i) & 31);

    float gate_a = (hi ? o_a : g0_a) * ig_a;
    float up_a = (hi ? g1_a : o_a) * ig_a;
    float gate_b = (hi ? o_b : g0_b) * ig_b;
    float up_b = (hi ? g1_b : o_b) * ig_b;

    if (limit > 0.f) {
      gate_a = fminf(gate_a, limit);
      up_a = fminf(fmaxf(up_a, -limit), limit);
      gate_b = fminf(gate_b, limit);
      up_b = fminf(fmaxf(up_b, -limit), limit);
    }

    const float e_a = __expf(-gate_a);
    const float e_b = __expf(-gate_b);
    const float d_a = __fdividef(up_a, __fadd_rn(1.0f, e_a));
    const float d_b = __fdividef(up_b, __fadd_rn(1.0f, e_b));
    const float y_a = __fmul_rn(gate_a, d_a);
    const float y_b = __fmul_rn(gate_b, d_b);

    float amax_a = fabsf(y_a);
    float amax_b = fabsf(y_b);
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 8));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 8));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 4));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 4));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 2));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 2));
    amax_a = fmaxf(amax_a, __shfl_xor_sync(FULL, amax_a, 1));
    amax_b = fmaxf(amax_b, __shfl_xor_sync(FULL, amax_b, 1));

    const uint32_t sf8_a = cvt_e4m3_byte(amax_a * W4_ACT_GS_DIV6);
    const uint32_t sf8_b = cvt_e4m3_byte(amax_b * W4_ACT_GS_DIV6);
    const float mul_a = __shfl_sync(FULL, is_rep ? inv_e4m3_sm[sf8_a & 127u] : 0.0f, src_bcast);
    const float mul_b = __shfl_sync(FULL, is_rep ? inv_e4m3_sm[sf8_b & 127u] : 0.0f, src_bcast);
    const float yq_a = y_a * mul_a;
    const float yq_b = y_b * mul_b;

    const float yq_a_hi = __shfl_xor_sync(FULL, yq_a, 1);
    const float yq_b_hi = __shfl_xor_sync(FULL, yq_b, 1);
    const uint32_t b_a = cvt_e2m1x2(yq_a, yq_a_hi);
    const uint32_t b_b = cvt_e2m1x2(yq_b, yq_b_hi);

    const uint32_t b2_a = b_a | (__shfl_down_sync(FULL, b_a, 2) << 8);
    const uint32_t b2_b = b_b | (__shfl_down_sync(FULL, b_b, 2) << 8);
    const uint32_t w0_a = b2_a | (__shfl_down_sync(FULL, b2_a, 4) << 16);
    const uint32_t w0_b = b2_b | (__shfl_down_sync(FULL, b2_b, 4) << 16);

    const uint32_t w0_b_sh = __shfl_up_sync(FULL, w0_b, 4);
    if ((lane & 3) == 0) {
      const int is_b = (lane >> 2) & 1;
      const int r_loc = i + is_b * 2 + hi_i;
      const uint32_t w_store = is_b ? w0_b_sh : w0_a;
      *reinterpret_cast<uint32_t*>(q_sm + r_loc * 32 + q * 8 + ((lane >> 3) & 1) * 4) = w_store;
    }

    const uint32_t sf8_a1 = __shfl_xor_sync(FULL, sf8_a, 16);
    const uint32_t sf8_b1 = __shfl_xor_sync(FULL, sf8_b, 16);
    if (lane == 0) {
      const uint32_t sf_pack =
          (sf8_a & 0xFFu) | ((sf8_a1 & 0xFFu) << 8) | ((sf8_b & 0xFFu) << 16) | ((sf8_b1 & 0xFFu) << 24);
      const int rg = h * 4 + (i >> 2);
      sf_sm_u32[sub * SF_SUB_U32 + (rg * 8 + k) * 4 + q] = sf_pack;
    }
  }
}
#endif

// ==============================================================================================================
// V13-F4 / V16-P3c-MoE UP-v13 & UP-v16: sm_110a 2-CTA Cluster TMA Multicast Native W4A4 UP (__cluster_dims__(2,1,1))
//   - CTA 0 WPROD claims dynamic units, broadcasts u to both CTAs via cluster DSMEM, and multicasts W_up_fp4 +
//     W_up_sfa (cta_mask = 0x3) across both CTAs simultaneously -> halves concurrent W_up (22.5 -> 11.25 MiB) &
//     halves W_up TMA fetches (256 tokens/cluster-chunk)!
//   - V16_BANKFIX == false (default V15.1): 100% byte-identical tf_thor_up_w4a4_v13.
//   - V16_BANKFIX == true (opt-in tf_thor_up_w4a4_v16, 100% lossless 0-bit-diff vs UP-v13):
//       * Zero-conflict 128-bit LDS.128 xrows_b gather (kills 4-way LDS.32 bank conflicts in BPROD!)
//       * L2::evict_last TMA gather4_hint on X_q + 2x-MLP L2::256B evict_last XSF + evict_last XINVGS (pairs 16 MiB pin!)
//       * Bank-staggered epi_q_sm (+16 B/sub) & epi_sf_sm (+16 B/sub) eliminating inter-sub SMEM bank collisions!
// ==============================================================================================================
template <bool DYN, bool V16_BANKFIX = false>
__device__ __forceinline__ void body_up_w4a4_v13_impl(
    const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
    const CUtensorMap* tmx_fp4, const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert((W4_UP13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr int TPU = UP12_TPU;
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  constexpr int EPI_Q_SUB_B = V16_BANKFIX ? UP16_EPI_Q_SUB_B : (2 * 16 * 32);
  constexpr int EPI_Q_BYTES = V16_BANKFIX ? UP16_EPI_Q : UP12_EPI_Q;
  constexpr int EPI_SF_SUB_U32 = V16_BANKFIX ? UP16_EPI_SF_SUB_U32 : (8 * 8 * 4);
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * UP4_MAX_ST + 2 * UP12_SFB + 2 * UP12_SW + 2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ __align__(16) int xrows_b[W4_N];
  __shared__ int xrows_sf[W4_N];
  __shared__ __align__(16) float epi_ig_sm[W4_N];
  __shared__ __align__(16) float inv_e4m3_sm[128];
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                                        // 128 KiB (8 x 16 KiB)
  uint8_t* wfp4 = bmem + UP4_MAX_ST * W4_BFP4;                                 //  64 KiB (4 x 16 KiB)
  uint8_t* sfa_sm = wfp4 + UP12_SW * W4_WFP4;                                  //   8 KiB (4 x  2 KiB)
  uint8_t* sfb_sm = sfa_sm + UP12_SW * W4_SFST;                                //   4 KiB (2 x  2 KiB)
  uint8_t* epi_q_sm = sfb_sm + UP12_SFB * W4_SFST;                             //   4 KiB (or 4,160 B V16 staggered)
  uint32_t* epi_sf_sm = reinterpret_cast<uint32_t*>(epi_q_sm + EPI_Q_BYTES);   //   4 KiB (or 4,160 B V16 staggered)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_MAX_ST;
  const uint32_t sffull = bempty + 8 * UP4_MAX_ST;
  const uint32_t sfempty = sffull + 8 * UP12_SFB;
  const uint32_t wfull = sfempty + 8 * UP12_SFB;
  const uint32_t wempty = wfull + 8 * UP12_SW;
  const uint32_t dfull = wempty + 8 * UP12_SW;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const uint32_t cta = cluster_rank();
  const int cl_id = (int)(blockIdx.x >> 1);
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > UP4_MAX_ST) return;

  if (threadIdx.x < 128) inv_e4m3_sm[threadIdx.x] = W4_INV_E4M3[threadIdx.x];
  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_MAX_ST; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SFB; ++i) {
      bar_init(sffull + 8 * i, 1);
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);  // Both CTA 0 and CTA 1 MMAW arrive on CTA 0's wempty!
    }
    for (int i = 0; i < UP4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_UP13_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_UP13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 256;
  const uint32_t tsfa_base = tb + 384;

  if (warp == W4_UP13_WPROD) {
    if (cta == 0u && lane == 0) {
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
          push_dyn_u_cluster<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = cl_id + (seq++) * n_cl;
          if (u >= units) break;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        }
        const Item im = un_.im;
        const int t0 = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + 255) >> 8;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k) {
            const int tile = t0 + k;
            const int w_row0 = (im.e * T + tile) * 128;
            const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % UP12_SW;
              bar_wait(wempty + 8 * wslot, ((ih / UP12_SW) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const uint32_t tx_bytes = (uint32_t)(W4_WFP4 + W4_SFST);
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              tma2d_mcast(su32(wfp4 + wslot * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u, pol);
              bulk_mcast(su32(sfa_sm + wslot * W4_SFST), W_sfa + (sfa_tile_off + st) * W4_SFST, (uint32_t)W4_SFST, fb,
                         0x3u, pol);
            }
          }
        }
      }
    }
  } else if (warp == W4_UP13_BPROD) {
    [[maybe_unused]] uint64_t pol_x = 0ull;
    if constexpr (V16_BANKFIX) pol_x = evict_last4();
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        __syncwarp();
        if constexpr (V16_BANKFIX) {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int idx = g * 32 + lane;
            xrows_b[idx] = div_slots(__ldg(members + c_first + min(idx, c_cnt - 1)), slots);
          }
        } else {
          for (int n = lane; n < c_cnt; n += 32) {
            xrows_b[n] = div_slots(__ldg(members + c_first + n), slots);
          }
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
        if (lane < ng) {
          if constexpr (V16_BANKFIX) {
            // Single 128-bit LDS.128 (0.0-way bank conflicts vs 4-way LDS.32 x 4!).
            const int4 rv = reinterpret_cast<const int4*>(xrows_b)[lane];
            r[0] = rv.x;
            r[1] = rv.y;
            r[2] = rv.z;
            r[3] = rv.w;
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] = xrows_b[min(4 * lane + i, c_cnt - 1)];
          }
        }
        const uint32_t bytes = (uint32_t)ng * 512u;
        const uint32_t epar = (ch_idx & 1) ^ 1;
        for (int st = 0; st < nst; ++st) {
          bar_wait(bempty + 8 * st, epar);
          if (lane == 0) bar_expect(bfull + 8 * st, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + st * W4_BFP4) + (uint32_t)lane * 512u;
            if constexpr (V16_BANKFIX) {
              gather4_hint(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st, pol_x);
            } else {
              gather4(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st);
            }
          }
        }
        ++ch_idx;
      }
    }
  } else if (warp == W4_UP13_SFPROD) {
    [[maybe_unused]] uint64_t pol_sf = 0ull;
    if constexpr (V16_BANKFIX) pol_sf = evict_last4();
    int bi = 0, seq = 0;
    const bool pair_32b = ((sf_stride & 31) == 0) && ((nst & 1) == 0);
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        __syncwarp();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int idx = g * 32 + lane;
          xrows_sf[idx] = (idx < c_cnt) ? div_slots(__ldg(members + c_first + idx), slots) : -1;
        }
        __syncwarp();
        if (pair_32b) {
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm;
          uint8_t* const sdst1 = sfb_sm + W4_SFST;
          for (int st = 0; st < nst; st += 2, bi += 2) {
            const uint32_t epar = ((bi >> 1) & 1) ^ 1;
            bar_wait(sfempty + 0, epar);
            bar_wait(sfempty + 8, epar);
            if constexpr (V16_BANKFIX) {
              // 2x-MLP hoisted XSF loads with L2::256B + L2::evict_last (keeps 4 MiB XSF L2-hot, 1 __syncwarp!).
              uint4 sv0[4], sv1[4];
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int r0 = xrows_sf[g * 32 + j];
                sv0[g] = (r0 >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r0 * sf_stride + (st + half) * 16, pol_sf)
                                   : make_uint4(0u, 0u, 0u, 0u);
              }
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int r1 = xrows_sf[g * 32 + 16 + j];
                sv1[g] = (r1 >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r1 * sf_stride + (st + half) * 16, pol_sf)
                                   : make_uint4(0u, 0u, 0u, 0u);
              }
              if (half == 0) {
                *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + j * 16) = make_uint4(sv0[0].x, sv0[1].x, sv0[2].x, sv0[3].x);
                *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + j * 16) = make_uint4(sv0[0].y, sv0[1].y, sv0[2].y, sv0[3].y);
                *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + j * 16) = make_uint4(sv0[0].z, sv0[1].z, sv0[2].z, sv0[3].z);
                *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + j * 16) = make_uint4(sv0[0].w, sv0[1].w, sv0[2].w, sv0[3].w);
                *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + (16 + j) * 16) = make_uint4(sv1[0].x, sv1[1].x, sv1[2].x, sv1[3].x);
                *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + (16 + j) * 16) = make_uint4(sv1[0].y, sv1[1].y, sv1[2].y, sv1[3].y);
                *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + (16 + j) * 16) = make_uint4(sv1[0].z, sv1[1].z, sv1[2].z, sv1[3].z);
                *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + (16 + j) * 16) = make_uint4(sv1[0].w, sv1[1].w, sv1[2].w, sv1[3].w);
              }
              __syncwarp();
              if (half != 0) {
                *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + j * 16) = make_uint4(sv0[0].x, sv0[1].x, sv0[2].x, sv0[3].x);
                *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + j * 16) = make_uint4(sv0[0].y, sv0[1].y, sv0[2].y, sv0[3].y);
                *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + j * 16) = make_uint4(sv0[0].z, sv0[1].z, sv0[2].z, sv0[3].z);
                *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + j * 16) = make_uint4(sv0[0].w, sv0[1].w, sv0[2].w, sv0[3].w);
                *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + (16 + j) * 16) = make_uint4(sv1[0].x, sv1[1].x, sv1[2].x, sv1[3].x);
                *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + (16 + j) * 16) = make_uint4(sv1[0].y, sv1[1].y, sv1[2].y, sv1[3].y);
                *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + (16 + j) * 16) = make_uint4(sv1[0].z, sv1[1].z, sv1[2].z, sv1[3].z);
                *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + (16 + j) * 16) = make_uint4(sv1[0].w, sv1[1].w, sv1[2].w, sv1[3].w);
              }
            } else {
#pragma unroll 1
              for (int p_hi = 0; p_hi < 2; ++p_hi) {
                const int row_in_q = p_hi * 16 + j;
                uint4 sv[4];
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                  const int r = xrows_sf[g * 32 + row_in_q];
                  sv[g] = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)r * sf_stride + (st + half) * 16))
                                   : make_uint4(0u, 0u, 0u, 0u);
                }
                if (half == 0) {
                  *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
                  *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
                  *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
                  *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
                }
                __syncwarp();
                if (half != 0) {
                  *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
                  *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
                  *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
                  *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
                }
              }
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(sffull + 0);
              bar_arrive(sffull + 8);
            }
          }
        } else {
          for (int st = 0; st < nst; ++st, ++bi) {
            const int sfslot = bi & 1;
            bar_wait(sfempty + 8 * sfslot, ((bi >> 1) & 1) ^ 1);
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int r = xrows_sf[g * 32 + lane];
              if constexpr (V16_BANKFIX) {
                sv[g] = (r >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r * sf_stride + st * 16, pol_sf)
                                 : make_uint4(0u, 0u, 0u, 0u);
              } else {
                sv[g] = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)r * sf_stride + st * 16))
                                 : make_uint4(0u, 0u, 0u, 0u);
              }
            }
            uint8_t* const sdst = sfb_sm + sfslot * W4_SFST;
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(sffull + 8 * sfslot);
          }
        }
      }
    }
  } else if (warp == W4_UP13_MMAW) {
    int ih = 0, bi = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k) {
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % UP12_SW;
              bar_wait(wfull + 8 * wslot, (ih / UP12_SW) & 1);
              if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
            }
          }
          continue;
        }
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        const uint32_t bpar = ch_idx & 1;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dempty + 8 * db, ((di / UP4_ND) & 1) ^ 1);
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st, ++ih) {
            const int wslot = ih % UP12_SW;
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
            bar_wait(wfull + 8 * wslot, (ih / UP12_SW) & 1);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + wslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + wslot * 16;
            const uint32_t tsfb = tsfb_base + st * 16;
            const uint32_t as = su32(wfp4 + wslot * W4_WFP4);
            const uint32_t bs = su32(bmem + st * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
            commit_e(mapa_u32(wempty + 8 * wslot, 0u));
            if (k + 1 == nt) commit_e(bempty + 8 * st);
          }
          commit_e(dfull + 8 * db);
        }
        ++ch_idx;
      }
    }
  } else {
    const int w = warp - W4_UP13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const int q_stride = N >> 1;
    const int sf_stride_out = N >> 4;
    const bool sf_vec16 = ((reinterpret_cast<uintptr_t>(out_sf) & 15u) == 0) && ((sf_stride_out & 15) == 0);
    [[maybe_unused]] uint64_t pol_ig = 0ull;
    if constexpr (V16_BANKFIX) pol_ig = evict_last4();
    int di = 0, qbuf = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        if (c0 < nm && q == 0) {
          const int idx = c0 + lane;
          if constexpr (V16_BANKFIX) {
            epi_ig_sm[idx] =
                (idx < c_cnt) ? ld_l2_hint_f32(XINVGS + div_slots(__ldg(members + c_first + idx), slots), pol_ig) : 0.0f;
          } else {
            epi_ig_sm[idx] = (idx < c_cnt) ? __ldg(XINVGS + div_slots(__ldg(members + c_first + idx), slots)) : 0.0f;
          }
        }
        float ig_mine = 0.0f;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            if (k == 0) {
              bar_sync_sub4(sub);
              ig_mine = epi_ig_sm[c0 + lane];
            }
            const int tile = t0 + k;
#pragma unroll 1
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
                uint8_t* const q_sm = epi_q_sm + sub * EPI_Q_SUB_B + qbuf * 512;
                epi_up_fp4_stage_v13<16, EPI_SF_SUB_U32>(v, alpha, n0, ig_mine, lane, q, sub, h, k, q_sm, epi_sf_sm,
                                                         inv_e4m3_sm, limit);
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
                }
                qbuf ^= 1;
              }
            }
            if (k + 1 == nt) {
              bar_sync_sub4(sub);
              const bool use_v4_sf = sf_vec16 && (nt == 8) && (((t0 * 4) & 15) == 0);
#pragma unroll
              for (int rgi = 0; rgi < 2; ++rgi) {
                const int rg = q * 2 + rgi;
                const int r_base = c0 + 4 * rg;
                if (r_base < c_cnt) {
                  const uint32_t w_in = epi_sf_sm[sub * EPI_SF_SUB_U32 + rg * 32 + lane];
                  const uint32_t p1 = __shfl_xor_sync(FULL, w_in, 1);
                  const uint32_t t1 = (lane & 1) ? __byte_perm(p1, w_in, 0x7362u) : __byte_perm(w_in, p1, 0x5140u);
                  const uint32_t p2 = __shfl_xor_sync(FULL, t1, 2);
                  const uint32_t t2 = (lane & 2) ? __byte_perm(p2, t1, 0x7632u) : __byte_perm(t1, p2, 0x5410u);
                  const int r_out = lane >> 3;
                  const int k_out = lane & 7;
                  const int src_q = ((r_out & 1) << 1) | (r_out >> 1);
                  const uint32_t sf_word = __shfl_sync(FULL, t2, k_out * 4 + src_q);
                  const int r_local = r_base + r_out;
                  if (use_v4_sf) {
                    const int base_l = lane & ~3;
                    const uint32_t sw1 = __shfl_sync(FULL, sf_word, base_l + 1);
                    const uint32_t sw2 = __shfl_sync(FULL, sf_word, base_l + 2);
                    const uint32_t sw3 = __shfl_sync(FULL, sf_word, base_l + 3);
                    if ((lane & 3) == 0 && r_local < c_cnt) {
                      void* dst_sf = out_sf + (size_t)(c_first + r_local) * sf_stride_out + (size_t)(t0 + k_out) * 4;
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst_sf), "r"(sf_word), "r"(sw1),
                                   "r"(sw2), "r"(sw3)
                                   : "memory");
                    }
                  } else if (r_local < c_cnt && k_out < nt) {
                    void* dst_sf = out_sf + (size_t)(c_first + r_local) * sf_stride_out + (size_t)(t0 + k_out) * 4;
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sf_word) : "memory");
                  }
                }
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
  }
  tc_before();
  cluster_sync();
  if (warp == W4_UP13_MMAW) {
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
// V13-F4 DN_Y16_v13: sm_110a 2-CTA Cluster TMA Multicast Native W4A4 DOWN (__cluster_dims__(2, 1, 1))
//   - 100% bit-exact paired BF16 Y16 slots (0-diff vs DN_Y16_v12).
// ==============================================================================================================
template <bool DYN>
__device__ __forceinline__ void body_down_w4a4_y16_v13_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,
    const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
    int N, int skip, int n_items, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr) {
#if TF_THOR_TC
  static_assert((W4_DN13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr int TPU = DN4_TPU;  // 8 tiles = 1024 ch/cluster
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;

  const uint32_t cta = cluster_rank();
  const int cl_id = (int)(blockIdx.x >> 1);
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN13_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp == W4_DN13_WPROD) {
    if (cta == 0u && lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0;
      for (;;) {
        int u;
        Unit un_;
        if constexpr (DYN) {
          for (;;) {
            u = atomicAdd(&dyn_ctr[0], 1);
            if (u >= units || unit_at(items, skip, u, T, TU, TPU, un_)) break;
          }
          push_dyn_u_cluster<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = cl_id + (seq++) * n_cl;
          if (u >= units) break;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        }
        const Item im = un_.im;
        const int t0 = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + 255) >> 8;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
            const uint32_t fb = wfull + 8 * wslot;
            const int tile = t0 + k;
            const int w_row0 = (im.e * T + tile) * 128;
            const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
            const uint32_t tx_bytes = (uint32_t)(nst * (W4_WFP4 + W4_SFST));
            bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
            bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
            for (int st = 0; st < nst; ++st) {
              tma2d_mcast(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u, pol);
            }
            bulk_mcast(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                       (uint32_t)(nst * W4_SFST), fb, 0x3u, pol);
          }
        }
      }
    }
  } else if (warp == W4_DN13_BPROD) {
    const uint64_t pol_act = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm + (bslot * DN4_MAX_ST + 0) * W4_SFST;
          uint8_t* const sdst1 = sfb_sm + (bslot * DN4_MAX_ST + 1) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * 32 + half * 16))
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            if (half == 0) {
              *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
            __syncwarp();
            if (half != 0) {
              *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
          }
        } else {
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
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
        ++ch_idx;
      }
    }
  } else if (warp == W4_DN13_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
            __syncwarp();
            if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
          }
          continue;
        }
        const int bslot = ch_idx % DN12_SB;
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          // Key tsfa_empty strictly to `di` (NOT `ih_tile`!): c_cnt <= 0 advances ih_tile without committing tsfa_empty,
          // so using `di` guarantees exact 1:1 parity for ANY nt (odd, even, or tail tiles).
          const int tbank = di & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((di >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
        ++ch_idx;
      }
    }
  } else {
    const int w = warp - W4_DN13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float ascale = __ldg(scale + im.e) * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_mr = 0;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) my_mr = __ldg(members + c_first + idx);
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = (t0 + k) * 128 + q * 32;
            const int ch = ch_base + lane;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              epi_down_w4_y16_cw32<16>(v, ascale, c0 + 16 * h, c_cnt, my_mr, lane, ch, out, N);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  if (warp == W4_DN13_MMAW) {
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
// V15-P1 DN_SUM_v15: sm_110a 2-CTA Cluster TMA Multicast Epoch-Synchronized L2-Fit DN_SUM (__cluster_dims__(2,1,1))
//   - Combines V13-F4 2-CTA TMA multicast (halves concurrent experts 20->10 & W_down TMA fetches 2x via 256-tok
//     cluster chunks!) with V15-P1 epoch-synchronized band-outer L2 residency (B=4, TPU=2 -> 18 MiB act[band] +
//     8 MiB out_sum[band,cg] = 26 MiB < 32 MiB Thor L2; 0 Y16 bounce; exact FP32 REDG.v4 accumulation!).
//   - Drop-in 21-arg ABI matching `tf_thor_down_w4a4_sum_v12`; launch with `.cluster = .{2, 1, 1}`,
//     `grid = clusterGridX(n_items, sms)`, `block = W4_DN13_THREADS (608)`, `shared = DN13_SMEM (184,320 B)`.
// ==============================================================================================================
template <bool DYN, bool OUT_BF16 = false, bool L2_TILE = false>
__device__ __forceinline__ void body_down_w4a4_sum_v15_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
    const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, int slots,
    void* __restrict__ out_sum, int M_rows, int N, int num_bands, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only) {
#if TF_THOR_TC
  static_assert((W4_DN13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  static_assert(!(L2_TILE && OUT_BF16), "V16.1 L2_TILE accumulates in exact FP32");
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;

  const uint32_t cta = cluster_rank();
  const int cl_id = (int)(blockIdx.x >> 1);
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const bool cg_outer = (tpu_override >= 100);
  const int raw_tpu = cg_outer ? (tpu_override - 100) : tpu_override;
  int tpu = (raw_tpu > 0) ? raw_tpu : DN12_TPU_DEFAULT;
  if (tpu > T) tpu = T;
  const int TU = (T + tpu - 1) / tpu;
  const int nb_eff = max(1, min(num_bands, DN12_MAX_BANDS));
  const int b_start = (band_only >= 0) ? band_only : 0;
  const int nb_run = (band_only >= 0) ? ((band_only < nb_eff) ? 1 : 0) : nb_eff;
  const int cg_start = (cg_only >= 0) ? cg_only : 0;
  const int num_cgs = (cg_only >= 0) ? ((cg_only < TU) ? 1 : 0) : TU;
  const int n_epochs = nb_run * num_cgs;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  const int row_lo_tile = L2_TILE ? (int)(((int64_t)b_start * M_rows) / nb_eff) : 0;
  const int tile_nt = min(tpu, max(0, T - cg_start * tpu));
  const int out_stride = L2_TILE ? (tile_nt * 128) : N;

  const size_t tok_per_band = (size_t)((max(1, M_rows) + nb_eff - 1) / nb_eff);
  const size_t act_band_bytes = tok_per_band * (size_t)max(1, slots - 1) * (size_t)KG * 18ull;
  const size_t out_band_bytes = tok_per_band * (size_t)(tpu * 128) * (OUT_BF16 ? 2ull : 4ull);
  const bool act_fits_l2 = (act_band_bytes + out_band_bytes) <= (28ull << 20);

  auto decode_unit = [&](int u, BandUnit& un_, int& cg_rel_out) -> bool {
    cg_rel_out = u >> 20;
    const int item_idx = u & 0xFFFFF;
    const int cg = cg_start + cg_rel_out;
    const int4 raw = __ldg(reinterpret_cast<const int4*>(band_items) + item_idx);
    un_.im.e = raw.x;
    un_.im.first = raw.y;
    un_.im.cnt = raw.z;
    un_.band = raw.w;
    un_.t0 = cg * tpu;
    un_.nt = min(tpu, T - un_.t0);
    return un_.im.cnt > 0;
  };

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN13_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp == W4_DN13_WPROD) {
    if (cta == 0u && lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0, active_epoch = 0;
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b);
        const int hi = __ldg(band_offs + b + 1);
        const int cnt_b = max(0, hi - lo);
        if (cnt_b == 0) continue;
        const int cur_slot = (active_epoch & 1) ? 3 : 0;
        const bool keep_w_across_bands = L2_TILE ? (cg_outer && (b + 1 < nb_eff)) : (cg_outer && (b_rel + 1 < nb_run));
        const int snake_idx = L2_TILE ? (cg_outer ? b : (cg_start + cg_rel)) : ep;
        int s_static = cl_id;
        for (;;) {
          int iu;
          if constexpr (DYN) {
            iu = atomicAdd(&dyn_ctr[cur_slot], 1);
          } else {
            iu = s_static;
            s_static += n_cl;
          }
          if (iu >= cnt_b) break;
          const int item_idx = (snake_idx & 1) ? (hi - 1 - iu) : (lo + iu);
          const int u = (cg_rel << 20) | item_idx;
          BandUnit un_;
          int cg_rel_unused;
          if (!decode_unit(u, un_, cg_rel_unused)) continue;
          if constexpr (DYN) push_dyn_u_cluster<UQ>(u_ring, ufull, seq, u);
          const Item im = un_.im;
          const int t0 = un_.t0, nt = un_.nt;
          const int nchunks = (im.cnt + 255) >> 8;
          for (int c = 0; c < nchunks; ++c) {
            const uint64_t pol = (keep_w_across_bands || c + 1 < nchunks) ? pol_keep : pol_drop;
            for (int k = 0; k < nt; ++k, ++ih_tile) {
              const int wslot = ih_tile % DN12_SWT;
              bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const int tile = t0 + k;
              const int w_row0 = (im.e * T + tile) * 128;
              const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
              const uint32_t tx_bytes = (uint32_t)(nst * (W4_WFP4 + W4_SFST));
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              for (int st = 0; st < nst; ++st) {
                tma2d_mcast(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u,
                            pol);
              }
              bulk_mcast(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                         (uint32_t)(nst * W4_SFST), fb, 0x3u, pol);
            }
          }
        }
        if constexpr (DYN) {
          if (ep + 1 < n_epochs) grid_epoch_barrier_v15(dyn_ctr, active_epoch, n_cl);
        }
        ++active_epoch;
      }
      if constexpr (DYN) push_dyn_u_cluster<UQ>(u_ring, ufull, seq, -1);
    }
  } else if (warp == W4_DN13_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    auto do_bprod_unit = [&](int u) {
      BandUnit un_;
      int cg_rel = 0;
      if (!decode_unit(u, un_, cg_rel)) return;
      const bool keep_act = L2_TILE ? ((!cg_outer) && ((cg_start + cg_rel) + 1 < TU))
                                    : ((!cg_outer) && act_fits_l2 && (cg_rel + 1 < num_cgs));
      const uint64_t pol_act = keep_act ? pol_keep : pol_drop;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm + (bslot * DN4_MAX_ST + 0) * W4_SFST;
          uint8_t* const sdst1 = sfb_sm + (bslot * DN4_MAX_ST + 1) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * 32 + half * 16))
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            if (half == 0) {
              *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
            __syncwarp();
            if (half != 0) {
              *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
          }
        } else {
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
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
        ++ch_idx;
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_bprod_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = cl_id; iu < cnt_b; iu += n_cl) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_bprod_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  } else if (warp == W4_DN13_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    auto do_mma_unit = [&](int u) {
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) return;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
            __syncwarp();
            if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
          }
          continue;
        }
        const int bslot = ch_idx % DN12_SB;
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          // Key tsfa_empty strictly to `di` (NOT `ih_tile`!): c_cnt <= 0 advances ih_tile without committing tsfa_empty.
          const int tbank = di & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((di >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
        ++ch_idx;
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_mma_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = cl_id; iu < cnt_b; iu += n_cl) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_mma_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  } else {
    // W0..15 (EPI): 16 warps (warp%4 == q for tcgen05 TMEM!), 0 SMEM, 0 bar_sync, vectorized REDG.E.ADD.F32x4!
    const int w = warp - W4_DN13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    auto do_epi_unit = [&](int u) {
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) return;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale = alpha * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_row = 0;
        float my_wt = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int p = __ldg(members + c_first + idx);
            const int g_row = div_slots(p, slots);
            my_row = L2_TILE ? (g_row - row_lo_tile) : g_row;
            my_wt = __ldg(wts + p) * ascale;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = (L2_TILE ? k : (t0 + k)) * 128 + q * 32;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              if constexpr (OUT_BF16) {
                epi_down_w4_sum_bf16_v4<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt, lane, ch_base,
                                            reinterpret_cast<__nv_bfloat16*>(out_sum), N);
              } else {
                epi_down_w4_sum_v4<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt, lane, ch_base,
                                       reinterpret_cast<float*>(out_sum), out_stride);
              }
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    };
    if constexpr (DYN) {
      for (;;) {
        const int u = next_dyn_u<UQ>(u_ring, ufull, seq);
        if (u < 0) break;
        do_epi_unit(u);
      }
    } else {
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b), hi = __ldg(band_offs + b + 1), cnt_b = max(0, hi - lo);
        for (int iu = cl_id; iu < cnt_b; iu += n_cl) {
          const int item_idx = (ep & 1) ? (hi - 1 - iu) : (lo + iu);
          do_epi_unit((cg_rel << 20) | item_idx);
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  if (warp == W4_DN13_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  if constexpr (DYN) finish_dyn_ctr_v15(dyn_ctr);
#else
  __trap();
#endif
}

// ==============================================================================================================
// V16.1 L2-Resident <= 16 MiB FP32 Scratch Tile Zero & Flush+Zero Kernels (< 24 regs, 0 spills):
//   - f32_tile_zero_v161_impl: initializes scratch_f32 [max_band_rows, tile_cols] directly in L2 via full-line
//     128B L2::evict_last STG.128 (0 B DRAM read/write when paired with persisting L2 window!).
//   - f32_tile_to_bf16_zero_v161_impl: 1 warp/row, 32.0/32B coalesced LDG.128 from L2-hot scratch_f32, single exact
//     FP32->BF16 rounding, streaming STG.64 (st.global.cs.v2.u32) to out_bf16 [M, N], and simultaneous L2::evict_last
//     STG.128 zero of scratch_f32 for the next (band, cg) epoch (do_zero == 0 drops L2 cleanly on final epoch).
// ==============================================================================================================
__device__ __forceinline__ void f32_tile_zero_v161_impl(float* __restrict__ scratch_f32, uint64_t n_float4) {
#if TF_THOR_TC
  const uint64_t pol_keep = evict_last4();
#endif
  const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
  const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t i = tid; i < n_float4; i += stride) {
#if TF_THOR_TC
    st_l2_hint_v4_zero(scratch_f32 + (i << 2), pol_keep);
#else
    *reinterpret_cast<uint4*>(scratch_f32 + (i << 2)) = make_uint4(0u, 0u, 0u, 0u);
#endif
  }
}

__device__ __forceinline__ void f32_tile_to_bf16_zero_v161_impl(
    float* __restrict__ scratch_f32, __nv_bfloat16* __restrict__ out_bf16, int row_lo, int band_rows, int col_lo,
    int tile_cols, int N, int do_zero) {
#if TF_THOR_TC
  const uint64_t pol_keep = evict_last4();
  const uint64_t pol_rd = do_zero ? pol_keep : evict_first();
#endif
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_cta = blockDim.x >> 5;
  const int r0 = (int)blockIdx.x * warps_per_cta + warp_in_cta;
  const int r_step = (int)gridDim.x * warps_per_cta;
  const int lane4 = lane << 2;

  if (tile_cols == 256) {
    for (int r = r0; r < band_rows; r += r_step) {
      float* const s_row = scratch_f32 + (size_t)r * 256;
      __nv_bfloat16* const o_row = out_bf16 + (size_t)(row_lo + r) * N + col_lo;
#if TF_THOR_TC
      const float4 f0 = ld_l2_hint_f4(s_row + lane4, pol_rd);
      const float4 f1 = ld_l2_hint_f4(s_row + 128 + lane4, pol_rd);
      if (do_zero) {
        st_l2_hint_v4_zero(s_row + lane4, pol_keep);
        st_l2_hint_v4_zero(s_row + 128 + lane4, pol_keep);
      }
      uint32_t bf00, bf01, bf10, bf11;
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf00) : "f"(f0.x), "f"(f0.y));
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf01) : "f"(f0.z), "f"(f0.w));
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf10) : "f"(f1.x), "f"(f1.y));
      asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf11) : "f"(f1.z), "f"(f1.w));
      st_cs_u2(o_row + lane4, bf00, bf01);
      st_cs_u2(o_row + 128 + lane4, bf10, bf11);
#else
      const float4 f0 = *reinterpret_cast<const float4*>(s_row + lane4);
      const float4 f1 = *reinterpret_cast<const float4*>(s_row + 128 + lane4);
      if (do_zero) {
        *reinterpret_cast<uint4*>(s_row + lane4) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_row + 128 + lane4) = make_uint4(0u, 0u, 0u, 0u);
      }
      const uint32_t bf00 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.x)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.y)) << 16);
      const uint32_t bf01 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.z)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.w)) << 16);
      const uint32_t bf10 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1.x)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1.y)) << 16);
      const uint32_t bf11 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1.z)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1.w)) << 16);
      *reinterpret_cast<uint2*>(o_row + lane4) = make_uint2(bf00, bf01);
      *reinterpret_cast<uint2*>(o_row + 128 + lane4) = make_uint2(bf10, bf11);
#endif
    }
    return;
  }

  for (int r = r0; r < band_rows; r += r_step) {
    float* const s_row = scratch_f32 + (size_t)r * tile_cols;
    __nv_bfloat16* const o_row = out_bf16 + (size_t)(row_lo + r) * N + col_lo;
    for (int c0 = 0; c0 < tile_cols; c0 += 128) {
      const int col = c0 + lane4;
      if (col + 3 < tile_cols) {
#if TF_THOR_TC
        const float4 f0 = ld_l2_hint_f4(s_row + col, pol_rd);
        if (do_zero) st_l2_hint_v4_zero(s_row + col, pol_keep);
        uint32_t bf00, bf01;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf00) : "f"(f0.x), "f"(f0.y));
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf01) : "f"(f0.z), "f"(f0.w));
        st_cs_u2(o_row + col, bf00, bf01);
#else
        const float4 f0 = *reinterpret_cast<const float4*>(s_row + col);
        if (do_zero) *reinterpret_cast<uint4*>(s_row + col) = make_uint4(0u, 0u, 0u, 0u);
        const uint32_t bf00 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.x)) |
                              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.y)) << 16);
        const uint32_t bf01 = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.z)) |
                              ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0.w)) << 16);
        *reinterpret_cast<uint2*>(o_row + col) = make_uint2(bf00, bf01);
#endif
      }
    }
  }
}

// ==============================================================================================================
// V16.2 Strictly Deterministic L2-Resident <= 16 MiB Q23.40 int64 MoE Down Scratch (`TF_THOR_V162_L2SUM_DET=1`):
//   1. Replaces non-associative FP32 `red.relaxed.gpu.global.add.v4.f32` (which flipped ~2.3K BF16 midpoints/layer ->
//      8.3e-3 w7 / 2.1e-3 32K run-to-run NLL swings) with 100% associative/commutative Q23.40 `u64` fixed-point
//      (`red.relaxed.gpu.global.add.u64`, 0 ULP run-to-run variance, higher accuracy vs FP64 than FP32!).
//   2. Eliminates `u_ring[UQ=64]` wrap race via explicit `uempty[UQ]` mbarrier backpressure across all 36 consumer warps.
//   3. Enforces defensive unsigned `[0, band_rows)` row bounds check + GPU-release `finish_dyn_ctr_v162`.
//   4. Pairs with `i64_tile_to_bf16_zero_v162_impl` (100% coalesced 128B L2 reads/zeros + 128B streaming BF16 writes),
//      skipping `cuda_moe_native.zig`'s redundant 134.2 MB/L `cuMemsetD8Async` and capturing all epochs in 1 CUDA Graph!
// ==============================================================================================================
__device__ __forceinline__ void body_down_w4a4_sum_l2det_v162_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
    const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, int slots,
    uint64_t* __restrict__ scratch_u64, int M_rows, int N, int num_bands, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only) {
#if TF_THOR_TC
  static_assert((W4_DN13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  constexpr uint32_t U_CONSUMERS = 2u * (1u + 1u + (uint32_t)W4_DN13_EW);  // CTA 0+1: BPROD + MMAW + 16 EPI = 36 warps
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + 2 * UQ];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[UQ];

  uint8_t* bmem = smem;
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;
  const uint32_t uempty = ufull + 8 * UQ;

  const uint32_t cta = cluster_rank();
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const bool cg_outer = (tpu_override >= 100);
  const int raw_tpu = cg_outer ? (tpu_override - 100) : tpu_override;
  int tpu = (raw_tpu > 0) ? raw_tpu : DN12_TPU_DEFAULT;
  if (tpu > T) tpu = T;
  const int TU = (T + tpu - 1) / tpu;
  const int nb_eff = max(1, min(num_bands, DN12_MAX_BANDS));
  const int b_start = (band_only >= 0) ? band_only : 0;
  const int nb_run = (band_only >= 0) ? ((band_only < nb_eff) ? 1 : 0) : nb_eff;
  const int cg_start = (cg_only >= 0) ? cg_only : 0;
  const int num_cgs = (cg_only >= 0) ? ((cg_only < TU) ? 1 : 0) : TU;
  const int n_epochs = nb_run * num_cgs;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  const int row_lo_tile = (int)(((int64_t)b_start * M_rows) / nb_eff);
  const int row_hi_tile = (b_start + 1 < nb_eff) ? (int)(((int64_t)(b_start + 1) * M_rows) / nb_eff) : M_rows;
  const int band_rows_tile = max(0, row_hi_tile - row_lo_tile);
  const int tile_nt = min(tpu, max(0, T - cg_start * tpu));
  const int out_stride = tile_nt * 128;

  auto decode_unit = [&](int u, BandUnit& un_, int& cg_rel_out) -> bool {
    cg_rel_out = u >> 20;
    const int item_idx = u & 0xFFFFF;
    const int cg = cg_start + cg_rel_out;
    const int4 raw = __ldg(reinterpret_cast<const int4*>(band_items) + item_idx);
    un_.im.e = raw.x;
    un_.im.first = raw.y;
    un_.im.cnt = raw.z;
    un_.band = raw.w;
    un_.t0 = cg * tpu;
    un_.nt = min(tpu, T - un_.t0);
    return un_.im.cnt > 0;
  };

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN13_EW);
    }
    for (int i = 0; i < UQ; ++i) {
      bar_init(ufull + 8 * i, 1);
      bar_init(uempty + 8 * i, U_CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp == W4_DN13_WPROD) {
    if (cta == 0u && lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0, active_epoch = 0;
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b);
        const int hi = __ldg(band_offs + b + 1);
        const int cnt_b = max(0, hi - lo);
        if (cnt_b == 0) continue;
        const int cur_slot = (active_epoch & 1) ? 3 : 0;
        const bool keep_w_across_bands = cg_outer && (b + 1 < nb_eff);
        const int snake_idx = cg_outer ? b : (cg_start + cg_rel);
        for (;;) {
          const int iu = atomicAdd(&dyn_ctr[cur_slot], 1);
          if (iu >= cnt_b) break;
          const int item_idx = (snake_idx & 1) ? (hi - 1 - iu) : (lo + iu);
          const int u = (cg_rel << 20) | item_idx;
          BandUnit un_;
          int cg_rel_unused;
          if (!decode_unit(u, un_, cg_rel_unused)) continue;
          push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, u);
          const Item im = un_.im;
          const int t0 = un_.t0, nt = un_.nt;
          const int nchunks = (im.cnt + 255) >> 8;
          for (int c = 0; c < nchunks; ++c) {
            const uint64_t pol = (keep_w_across_bands || c + 1 < nchunks) ? pol_keep : pol_drop;
            for (int k = 0; k < nt; ++k, ++ih_tile) {
              const int wslot = ih_tile % DN12_SWT;
              bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const int tile = t0 + k;
              const int w_row0 = (im.e * T + tile) * 128;
              const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
              const uint32_t tx_bytes = (uint32_t)(nst * (W4_WFP4 + W4_SFST));
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              for (int st = 0; st < nst; ++st) {
                tma2d_mcast(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u,
                            pol);
              }
              bulk_mcast(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                         (uint32_t)(nst * W4_SFST), fb, 0x3u, pol);
            }
          }
        }
        if (ep + 1 < n_epochs) grid_epoch_barrier_v15(dyn_ctr, active_epoch, n_cl);
        ++active_epoch;
      }
      push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, -1);
    }
  } else if (warp == W4_DN13_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel = 0;
      if (!decode_unit(u, un_, cg_rel)) continue;
      const bool keep_act = (!cg_outer) && ((cg_start + cg_rel) + 1 < TU);
      const uint64_t pol_act = keep_act ? pol_keep : pol_drop;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane >> 1;
          const int half = lane & 1;
          uint8_t* const sdst0 = sfb_sm + (bslot * DN4_MAX_ST + 0) * W4_SFST;
          uint8_t* const sdst1 = sfb_sm + (bslot * DN4_MAX_ST + 1) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)(c_first + idx) * 32 + half * 16))
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            if (half == 0) {
              *reinterpret_cast<uint4*>(sdst0 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst0 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst0 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst0 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
            __syncwarp();
            if (half != 0) {
              *reinterpret_cast<uint4*>(sdst1 + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
              *reinterpret_cast<uint4*>(sdst1 + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
              *reinterpret_cast<uint4*>(sdst1 + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
              *reinterpret_cast<uint4*>(sdst1 + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            }
          }
        } else {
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
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
        ++ch_idx;
      }
    }
  } else if (warp == W4_DN13_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
            __syncwarp();
            if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
          }
          continue;
        }
        const int bslot = ch_idx % DN12_SB;
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          const int tbank = di & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((di >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
        ++ch_idx;
      }
    }
  } else {
    const int w = warp - W4_DN13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    int di = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale = alpha * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_row = -1;
        float my_wt = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int p = __ldg(members + c_first + idx);
            const int g_row = div_slots(p, slots);
            my_row = g_row - row_lo_tile;
            my_wt = __ldg(wts + p) * ascale;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = k * 128 + q * 32;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              epi_down_w4_sum_i64_det<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt, lane, ch_base, band_rows_tile,
                                          scratch_u64, out_stride);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  if (warp == W4_DN13_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  finish_dyn_ctr_v162(dyn_ctr);
#else
  (void)XSF; (void)sf_stride; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)band_items; (void)band_offs; (void)members; (void)wts; (void)slots;
  (void)scratch_u64; (void)M_rows; (void)N; (void)num_bands; (void)tmx_fp4;
  (void)tmx_w_fp4; (void)dyn_ctr; (void)tpu_override; (void)cg_only; (void)band_only;
  __trap();
#endif
}

// V16.2 Q23.40 int64 -> BF16 Flush & Simultaneous L2 Zero (< 24 regs, 0 spills, 100% coalesced 128B L2 & DRAM!).
// 1 warp/row, 32 lanes x 2 cols/step (64 cols/step -> 4 steps for tile_cols == 256):
//   - ld_l2_hint_s64x2 (16B/lane = 4 x 128B L2 lines)
//   - st_l2_hint_v4_zero (16B/lane = 4 x 128B L2 lines) when do_zero != 0
//   - strict IEEE `cvt.rn.f32.s64` * 2^-40 -> `cvt.rn.bf16x2.f32` -> `st_cs_u32` (4B/lane = exact 128B DRAM line!)
__device__ __forceinline__ void i64_tile_to_bf16_zero_v162_impl(
    uint64_t* __restrict__ scratch_u64, __nv_bfloat16* __restrict__ out_bf16, int row_lo, int band_rows, int col_lo,
    int tile_cols, int N, int do_zero) {
#if TF_THOR_TC
  const uint64_t pol_keep = evict_last4();
  const uint64_t pol_rd = do_zero ? pol_keep : evict_first();
#endif
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_cta = blockDim.x >> 5;
  const int r0 = (int)blockIdx.x * warps_per_cta + warp_in_cta;
  const int r_step = (int)gridDim.x * warps_per_cta;
  const int lane2 = lane << 1;

  if (tile_cols == 256) {
    for (int r = r0; r < band_rows; r += r_step) {
      uint64_t* const s_row = scratch_u64 + (size_t)r * 256;
      __nv_bfloat16* const o_row = out_bf16 + (size_t)(row_lo + r) * N + col_lo;
#pragma unroll
      for (int seg = 0; seg < 4; ++seg) {
        const int col = seg * 64 + lane2;
#if TF_THOR_TC
        int64_t s0, s1;
        ld_l2_hint_s64x2(s_row + col, pol_rd, s0, s1);
        if (do_zero) st_l2_hint_v4_zero(s_row + col, pol_keep);
        float f0, f1;
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f0) : "l"(s0));
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f1) : "l"(s1));
        uint32_t bf;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf) : "f"(f0 * L2DET_Q_INV_SCALE), "f"(f1 * L2DET_Q_INV_SCALE));
        st_cs_u32(o_row + col, bf);
#else
        const int64_t s0 = static_cast<int64_t>(s_row[col + 0]);
        const int64_t s1 = static_cast<int64_t>(s_row[col + 1]);
        if (do_zero) {
          s_row[col + 0] = 0ull;
          s_row[col + 1] = 0ull;
        }
        const float f0 = __ll2float_rn(s0) * L2DET_Q_INV_SCALE;
        const float f1 = __ll2float_rn(s1) * L2DET_Q_INV_SCALE;
        const uint32_t bf = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1)) << 16);
        *reinterpret_cast<uint32_t*>(o_row + col) = bf;
#endif
      }
    }
    return;
  }

  for (int r = r0; r < band_rows; r += r_step) {
    uint64_t* const s_row = scratch_u64 + (size_t)r * tile_cols;
    __nv_bfloat16* const o_row = out_bf16 + (size_t)(row_lo + r) * N + col_lo;
    for (int c0 = 0; c0 < tile_cols; c0 += 64) {
      const int col = c0 + lane2;
      if (col + 1 < tile_cols) {
#if TF_THOR_TC
        int64_t s0, s1;
        ld_l2_hint_s64x2(s_row + col, pol_rd, s0, s1);
        if (do_zero) st_l2_hint_v4_zero(s_row + col, pol_keep);
        float f0, f1;
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f0) : "l"(s0));
        asm("cvt.rn.f32.s64 %0, %1;" : "=f"(f1) : "l"(s1));
        uint32_t bf;
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf) : "f"(f0 * L2DET_Q_INV_SCALE), "f"(f1 * L2DET_Q_INV_SCALE));
        st_cs_u32(o_row + col, bf);
#else
        const int64_t s0 = static_cast<int64_t>(s_row[col + 0]);
        const int64_t s1 = static_cast<int64_t>(s_row[col + 1]);
        if (do_zero) {
          s_row[col + 0] = 0ull;
          s_row[col + 1] = 0ull;
        }
        const float f0 = __ll2float_rn(s0) * L2DET_Q_INV_SCALE;
        const float f1 = __ll2float_rn(s1) * L2DET_Q_INV_SCALE;
        const uint32_t bf = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f0)) |
                            ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(f1)) << 16);
        *reinterpret_cast<uint32_t*>(o_row + col) = bf;
#endif
      }
    }
  }
}


// ==============================================================================================================
// V17 MoE UP V2 (TF_THOR_V17_MOE_UP_V2=1, 100% bit-exact 0-ULP parity vs UP-v16):
//   1. Branchless 0-bank-conflict SFPROD (j = lane & 15; half = lane >> 4) eliminates half-warp STS predication,
//      removes mid-loop __syncwarp(), and cuts excessive shared wavefronts while keeping UP-v16 epilogue speed.
//   2. PROTO-1 compliant L2-balanced cache hints (0 cuCtxSetLimit lock): keeps 10 MiB active W13 + 4 MiB XSF +
//      bounded xq_keep_rows X_q via evict_last, streaming overflow X_q via evict_first.
// ==============================================================================================================
__device__ __forceinline__ void body_up_w4a4_v17_impl(
    const uint8_t* __restrict__ XSF, const float* __restrict__ XINVGS, int sf_stride, int slots,
    const uint8_t* __restrict__ W_sfa, const float* __restrict__ scale, int KG, int NB,
    const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,
    uint8_t* __restrict__ out_q, uint8_t* __restrict__ out_sf, int N, float limit, int skip, int n_items,
    const CUtensorMap* tmx_fp4, const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int xq_keep_rows) {
  [[maybe_unused]] constexpr bool DYN = true;
  [[maybe_unused]] constexpr bool V16_BANKFIX = true;
#if TF_THOR_TC
  static_assert((W4_UP13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr int TPU = UP12_TPU;
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  constexpr int EPI_Q_SUB_B = V16_BANKFIX ? UP16_EPI_Q_SUB_B : (2 * 16 * 32);
  constexpr int EPI_Q_BYTES = V16_BANKFIX ? UP16_EPI_Q : UP12_EPI_Q;
  constexpr int EPI_SF_SUB_U32 = V16_BANKFIX ? UP16_EPI_SF_SUB_U32 : (8 * 8 * 4);
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * UP4_MAX_ST + 2 * UP12_SFB + 2 * UP12_SW + 2 * UP4_ND + (DYN ? UQ : 0)];
  __shared__ uint32_t tslot;
  __shared__ __align__(16) int xrows_b[W4_N];
  __shared__ int xrows_sf[W4_N];
  __shared__ __align__(16) float epi_ig_sm[W4_N];
  __shared__ __align__(16) float inv_e4m3_sm[128];
  __shared__ int u_ring[DYN ? UQ : 1];

  uint8_t* bmem = smem;                                                        // 128 KiB (8 x 16 KiB)
  uint8_t* wfp4 = bmem + UP4_MAX_ST * W4_BFP4;                                 //  64 KiB (4 x 16 KiB)
  uint8_t* sfa_sm = wfp4 + UP12_SW * W4_WFP4;                                  //   8 KiB (4 x  2 KiB)
  uint8_t* sfb_sm = sfa_sm + UP12_SW * W4_SFST;                                //   4 KiB (2 x  2 KiB)
  uint8_t* epi_q_sm = sfb_sm + UP12_SFB * W4_SFST;                             //   4 KiB (or 4,160 B V16 staggered)
  uint32_t* epi_sf_sm = reinterpret_cast<uint32_t*>(epi_q_sm + EPI_Q_BYTES);   //   4 KiB (or 4,160 B V16 staggered)

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * UP4_MAX_ST;
  const uint32_t sffull = bempty + 8 * UP4_MAX_ST;
  const uint32_t sfempty = sffull + 8 * UP12_SFB;
  const uint32_t wfull = sfempty + 8 * UP12_SFB;
  const uint32_t wempty = wfull + 8 * UP12_SW;
  const uint32_t dfull = wempty + 8 * UP12_SW;
  const uint32_t dempty = dfull + 8 * UP4_ND;
  const uint32_t ufull = dempty + 8 * UP4_ND;

  const uint32_t cta = cluster_rank();
  const int cl_id = (int)(blockIdx.x >> 1);
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 2;
  const int TU = (T + TPU - 1) / TPU;
  const int ni = min(n_items, __ldg(counts));
  const int units = ni * TU;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > UP4_MAX_ST) return;

  if (threadIdx.x < 128) inv_e4m3_sm[threadIdx.x] = W4_INV_E4M3[threadIdx.x];
  if (threadIdx.x == 0) {
    for (int i = 0; i < UP4_MAX_ST; ++i) {
      bar_init(bfull + 8 * i, 1);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SFB; ++i) {
      bar_init(sffull + 8 * i, 1);
      bar_init(sfempty + 8 * i, 1);
    }
    for (int i = 0; i < UP12_SW; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);  // Both CTA 0 and CTA 1 MMAW arrive on CTA 0's wempty!
    }
    for (int i = 0; i < UP4_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_UP13_EW);
    }
    if constexpr (DYN) {
      for (int i = 0; i < UQ; ++i) bar_init(ufull + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_UP13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 256;
  const uint32_t tsfa_base = tb + 384;

  if (warp == W4_UP13_WPROD) {
    if (cta == 0u && lane == 0) {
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
          push_dyn_u_cluster<UQ>(u_ring, ufull, seq, u);
          if (u >= units) break;
        } else {
          u = cl_id + (seq++) * n_cl;
          if (u >= units) break;
          if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
        }
        const Item im = un_.im;
        const int t0 = un_.t0, nt = un_.nt;
        const int nchunks = (im.cnt + 255) >> 8;
        for (int c = 0; c < nchunks; ++c) {
          const uint64_t pol = (c + 1 < nchunks) ? pol_keep : pol_drop;
          for (int k = 0; k < nt; ++k) {
            const int tile = t0 + k;
            const int w_row0 = (im.e * T + tile) * 128;
            const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % UP12_SW;
              bar_wait(wempty + 8 * wslot, ((ih / UP12_SW) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const uint32_t tx_bytes = (uint32_t)(W4_WFP4 + W4_SFST);
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              tma2d_mcast(su32(wfp4 + wslot * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u, pol);
              bulk_mcast(su32(sfa_sm + wslot * W4_SFST), W_sfa + (sfa_tile_off + st) * W4_SFST, (uint32_t)W4_SFST, fb,
                         0x3u, pol);
            }
          }
        }
      }
    }
  } else if (warp == W4_UP13_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        __syncwarp();
        if constexpr (V16_BANKFIX) {
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            const int idx = g * 32 + lane;
            xrows_b[idx] = div_slots(__ldg(members + c_first + min(idx, c_cnt - 1)), slots);
          }
        } else {
          for (int n = lane; n < c_cnt; n += 32) {
            xrows_b[n] = div_slots(__ldg(members + c_first + n), slots);
          }
        }
        __syncwarp();
        const int ng = (c_cnt + 3) >> 2;
        int r[4];
        if (lane < ng) {
          if constexpr (V16_BANKFIX) {
            // Single 128-bit LDS.128 (0.0-way bank conflicts vs 4-way LDS.32 x 4!).
            const int4 rv = reinterpret_cast<const int4*>(xrows_b)[lane];
            r[0] = rv.x;
            r[1] = rv.y;
            r[2] = rv.z;
            r[3] = rv.w;
          } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) r[i] = xrows_b[min(4 * lane + i, c_cnt - 1)];
          }
        }
        const uint32_t bytes = (uint32_t)ng * 512u;
        const uint32_t epar = (ch_idx & 1) ^ 1;
        for (int st = 0; st < nst; ++st) {
          bar_wait(bempty + 8 * st, epar);
          if (lane == 0) bar_expect(bfull + 8 * st, bytes);
          __syncwarp();
          if (lane < ng) {
            const uint32_t dst = su32(bmem + st * W4_BFP4) + (uint32_t)lane * 512u;
            if constexpr (V16_BANKFIX) {
              const uint64_t pol_x = (r[0] < xq_keep_rows) ? pol_keep : pol_drop;
              gather4_hint(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st, pol_x);
            } else {
              gather4(dst, tmx_fp4, st * 128, r[0], r[1], r[2], r[3], bfull + 8 * st);
            }
          }
        }
        ++ch_idx;
      }
    }
  } else if (warp == W4_UP13_SFPROD) {
    [[maybe_unused]] uint64_t pol_sf = 0ull;
    if constexpr (V16_BANKFIX) pol_sf = evict_last4();
    int bi = 0, seq = 0;
    const bool pair_32b = ((sf_stride & 31) == 0) && ((nst & 1) == 0);
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        __syncwarp();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
          const int idx = g * 32 + lane;
          xrows_sf[idx] = (idx < c_cnt) ? div_slots(__ldg(members + c_first + idx), slots) : -1;
        }
        __syncwarp();
        if (pair_32b) {
          // V17 branchless 0-bank-conflict SFPROD: lanes 0..15 -> st0, lanes 16..31 -> st1 (0 excessive wavefronts, 0 mid-loop __syncwarp!).
          const int j = lane & 15;
          const int half = lane >> 4;
          uint8_t* const sdst = sfb_sm + half * W4_SFST;
          for (int st = 0; st < nst; st += 2, bi += 2) {
            const uint32_t epar = ((bi >> 1) & 1) ^ 1;
            bar_wait(sfempty + 0, epar);
            bar_wait(sfempty + 8, epar);
            if constexpr (V16_BANKFIX) {
              uint4 sv0[4], sv1[4];
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int r0 = xrows_sf[g * 32 + j];
                sv0[g] = (r0 >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r0 * sf_stride + (st + half) * 16, pol_sf)
                                   : make_uint4(0u, 0u, 0u, 0u);
              }
#pragma unroll
              for (int g = 0; g < 4; ++g) {
                const int r1 = xrows_sf[g * 32 + 16 + j];
                sv1[g] = (r1 >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r1 * sf_stride + (st + half) * 16, pol_sf)
                                   : make_uint4(0u, 0u, 0u, 0u);
              }
              *reinterpret_cast<uint4*>(sdst + 0 * 512 + j * 16) = make_uint4(sv0[0].x, sv0[1].x, sv0[2].x, sv0[3].x);
              *reinterpret_cast<uint4*>(sdst + 1 * 512 + j * 16) = make_uint4(sv0[0].y, sv0[1].y, sv0[2].y, sv0[3].y);
              *reinterpret_cast<uint4*>(sdst + 2 * 512 + j * 16) = make_uint4(sv0[0].z, sv0[1].z, sv0[2].z, sv0[3].z);
              *reinterpret_cast<uint4*>(sdst + 3 * 512 + j * 16) = make_uint4(sv0[0].w, sv0[1].w, sv0[2].w, sv0[3].w);
              *reinterpret_cast<uint4*>(sdst + 0 * 512 + (16 + j) * 16) = make_uint4(sv1[0].x, sv1[1].x, sv1[2].x, sv1[3].x);
              *reinterpret_cast<uint4*>(sdst + 1 * 512 + (16 + j) * 16) = make_uint4(sv1[0].y, sv1[1].y, sv1[2].y, sv1[3].y);
              *reinterpret_cast<uint4*>(sdst + 2 * 512 + (16 + j) * 16) = make_uint4(sv1[0].z, sv1[1].z, sv1[2].z, sv1[3].z);
              *reinterpret_cast<uint4*>(sdst + 3 * 512 + (16 + j) * 16) = make_uint4(sv1[0].w, sv1[1].w, sv1[2].w, sv1[3].w);
            }
            proxy_fence();
            __syncwarp();
            if (lane == 0) {
              bar_arrive(sffull + 0);
              bar_arrive(sffull + 8);
            }
          }
        } else {
          for (int st = 0; st < nst; ++st, ++bi) {
            const int sfslot = bi & 1;
            bar_wait(sfempty + 8 * sfslot, ((bi >> 1) & 1) ^ 1);
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int r = xrows_sf[g * 32 + lane];
              if constexpr (V16_BANKFIX) {
                sv[g] = (r >= 0) ? ld_l2_256_hint_v4(XSF + (size_t)r * sf_stride + st * 16, pol_sf)
                                 : make_uint4(0u, 0u, 0u, 0u);
              } else {
                sv[g] = (r >= 0) ? __ldg(reinterpret_cast<const uint4*>(XSF + (size_t)r * sf_stride + st * 16))
                                 : make_uint4(0u, 0u, 0u, 0u);
              }
            }
            uint8_t* const sdst = sfb_sm + sfslot * W4_SFST;
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
            proxy_fence();
            __syncwarp();
            if (lane == 0) bar_arrive(sffull + 8 * sfslot);
          }
        }
      }
    }
  } else if (warp == W4_UP13_MMAW) {
    int ih = 0, bi = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k) {
            for (int st = 0; st < nst; ++st, ++ih) {
              const int wslot = ih % UP12_SW;
              bar_wait(wfull + 8 * wslot, (ih / UP12_SW) & 1);
              if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
            }
          }
          continue;
        }
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        const uint32_t bpar = ch_idx & 1;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dempty + 8 * db, ((di / UP4_ND) & 1) ^ 1);
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st, ++ih) {
            const int wslot = ih % UP12_SW;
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
            bar_wait(wfull + 8 * wslot, (ih / UP12_SW) & 1);
            tc_after();
            const uint32_t sfa_s = su32(sfa_sm + wslot * W4_SFST);
            const uint32_t tsfa = tsfa_base + wslot * 16;
            const uint32_t tsfb = tsfb_base + st * 16;
            const uint32_t as = su32(wfp4 + wslot * W4_WFP4);
            const uint32_t bs = su32(bmem + st * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
            commit_e(mapa_u32(wempty + 8 * wslot, 0u));
            if (k + 1 == nt) commit_e(bempty + 8 * st);
          }
          commit_e(dfull + 8 * db);
        }
        ++ch_idx;
      }
    }
  } else {
    const int w = warp - W4_UP13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const int q_stride = N >> 1;
    const int sf_stride_out = N >> 4;
    const bool sf_vec16 = ((reinterpret_cast<uintptr_t>(out_sf) & 15u) == 0) && ((sf_stride_out & 15) == 0);
    [[maybe_unused]] uint64_t pol_ig = 0ull;
    if constexpr (V16_BANKFIX) pol_ig = evict_last4();
    int di = 0, qbuf = 0, seq = 0;
    for (;;) {
      const int u = DYN ? next_dyn_u<UQ>(u_ring, ufull, seq) : (cl_id + (seq++) * n_cl);
      if (u >= units) break;
      Unit un_;
      if (!unit_at(items, skip, u, T, TU, TPU, un_)) continue;
      const Item im = un_.im;
      const int t0 = un_.t0, nt = un_.nt;
      const float alpha = __ldg(scale + 2 * im.e + (lane >> 4));
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        if (c0 < nm && q == 0) {
          const int idx = c0 + lane;
          if constexpr (V16_BANKFIX) {
            epi_ig_sm[idx] =
                (idx < c_cnt) ? ld_l2_hint_f32(XINVGS + div_slots(__ldg(members + c_first + idx), slots), pol_ig) : 0.0f;
          } else {
            epi_ig_sm[idx] = (idx < c_cnt) ? __ldg(XINVGS + div_slots(__ldg(members + c_first + idx), slots)) : 0.0f;
          }
        }
        float ig_mine = 0.0f;
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % UP4_ND;
          bar_wait(dfull + 8 * db, (di / UP4_ND) & 1);
          tc_after();
          if (c0 < nm) {
            if (k == 0) {
              bar_sync_sub4(sub);
              ig_mine = epi_ig_sm[c0 + lane];
            }
            const int tile = t0 + k;
#pragma unroll 1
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
                uint8_t* const q_sm = epi_q_sm + sub * EPI_Q_SUB_B + qbuf * 512;
                epi_up_fp4_stage_v13<16, EPI_SF_SUB_U32>(v, alpha, n0, ig_mine, lane, q, sub, h, k, q_sm, epi_sf_sm,
                                                         inv_e4m3_sm, limit);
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
                }
                qbuf ^= 1;
              }
            }
            if (k + 1 == nt) {
              bar_sync_sub4(sub);
              const bool use_v4_sf = sf_vec16 && (nt == 8) && (((t0 * 4) & 15) == 0);
#pragma unroll
              for (int rgi = 0; rgi < 2; ++rgi) {
                const int rg = q * 2 + rgi;
                const int r_base = c0 + 4 * rg;
                if (r_base < c_cnt) {
                  const uint32_t w_in = epi_sf_sm[sub * EPI_SF_SUB_U32 + rg * 32 + lane];
                  const uint32_t p1 = __shfl_xor_sync(FULL, w_in, 1);
                  const uint32_t t1 = (lane & 1) ? __byte_perm(p1, w_in, 0x7362u) : __byte_perm(w_in, p1, 0x5140u);
                  const uint32_t p2 = __shfl_xor_sync(FULL, t1, 2);
                  const uint32_t t2 = (lane & 2) ? __byte_perm(p2, t1, 0x7632u) : __byte_perm(t1, p2, 0x5410u);
                  const int r_out = lane >> 3;
                  const int k_out = lane & 7;
                  const int src_q = ((r_out & 1) << 1) | (r_out >> 1);
                  const uint32_t sf_word = __shfl_sync(FULL, t2, k_out * 4 + src_q);
                  const int r_local = r_base + r_out;
                  if (use_v4_sf) {
                    const int base_l = lane & ~3;
                    const uint32_t sw1 = __shfl_sync(FULL, sf_word, base_l + 1);
                    const uint32_t sw2 = __shfl_sync(FULL, sf_word, base_l + 2);
                    const uint32_t sw3 = __shfl_sync(FULL, sf_word, base_l + 3);
                    if ((lane & 3) == 0 && r_local < c_cnt) {
                      void* dst_sf = out_sf + (size_t)(c_first + r_local) * sf_stride_out + (size_t)(t0 + k_out) * 4;
                      asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(dst_sf), "r"(sf_word), "r"(sw1),
                                   "r"(sw2), "r"(sw3)
                                   : "memory");
                    }
                  } else if (r_local < c_cnt && k_out < nt) {
                    void* dst_sf = out_sf + (size_t)(c_first + r_local) * sf_stride_out + (size_t)(t0 + k_out) * 4;
                    asm volatile("st.global.cs.u32 [%0], %1;" ::"l"(dst_sf), "r"(sf_word) : "memory");
                  }
                }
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
  }
  tc_before();
  cluster_sync();
  if (warp == W4_UP13_MMAW) {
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
// V17-v2 Zero-Y16 Vectorized 128-bit REDG L2-Striped MoE S2 (`TF_THOR_V17_L2_MOE_PAIR=1`):
//   Four compile-time specializations of ONE clean zero-spill kernel + fold template:
//     MODE 0 (f16):        1-bucket FP16 (10-bit mantissa), 128-bit REDG.E.ADD.F16x8  (8 elems/atomic, B=2 C=4 = 8 ep, 16 MiB tile!)
//     MODE 1 (pair4_f16):  4-bucket deterministic FP16,     128-bit REDG.E.ADD.F16x8  (100% commutative/det pair sum, 10-bit!)
//     MODE 2 (pair4_bf16): 4-bucket deterministic BF16,     128-bit REDG.E.ADD.BF16x8 (ALDRISE V8.1 pf18_pairs exact, 100% det!)
//     MODE 3 (f32):        1-bucket full FP32,              128-bit REDG.E.ADD.F32x4  (4 elems/atomic, B=2 C=8 = 16 ep, 16 MiB tile!)
//   Key hardware laws enforced:
//     - 8-shuffle 8x32 warp transpose (0 SMEM, 0 barriers, 0 spills) -> 16B aligned 128-bit REDG (8x fewer atomics than u32!).
//     - Branchless 0-bank-conflict BPROD (j = lane & 15; half = lane >> 4).
//     - L2::evict_first on W_down (last band) and L2::evict_last on pinned <=16 MiB accumulator tile.
//     - Scoreboard-safe post-STG `discard.global.L2` (CCTL.E.RML2 strictly AFTER STG + asm dep + __syncwarp()!).
// ==============================================================================================================
constexpr int V17_MODE_F16 = 0;
constexpr int V17_MODE_PAIR4_F16 = 1;
constexpr int V17_MODE_PAIR4_BF16 = 2;
constexpr int V17_MODE_F32 = 3;

#if TF_THOR_TC
template <int COLS, bool USE_F16, bool PAIR4>
__device__ __forceinline__ void epi_down_w4_l2vec_16b(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                      float my_wt, int my_bkt, int lane, int ch_base, int band_rows,
                                                      uint16_t* __restrict__ out_u16, int out_stride,
                                                      uint64_t pol_keep) {
  static_assert((COLS & 7) == 0, "COLS must be multiple of 8");
  const bool b0 = (lane & 1) != 0;
  const bool b1 = (lane & 2) != 0;
  const bool b2 = (lane & 4) != 0;
  const int r_oct = lane & 7;
  const int ch_off = ch_base + (lane & ~7);

#pragma unroll
  for (int i = 0; i < COLS; i += 8) {
    if (n0 + i >= cnt) break;
    const int base_l = (n0 + i) & 31;
    float a[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const float sc = __shfl_sync(FULL, my_wt, base_l + k);
      a[k] = __uint_as_float(v[i + k]) * sc;
    }

    // Stage 1 (xor 1): pair adjacent channels (2j, 2j+1) and pack 2x16-bit into uint32_t h[0..3]
    uint32_t h[4];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      const float p = __shfl_xor_sync(FULL, b0 ? a[2 * m] : a[2 * m + 1], 1);
      float lo = b0 ? p : a[2 * m];
      float hi = b0 ? a[2 * m + 1] : p;
      if constexpr (USE_F16) {
        lo = fminf(fmaxf(lo, -65504.0f), 65504.0f);
        hi = fminf(fmaxf(hi, -65504.0f), 65504.0f);
        asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h[m]) : "f"(lo), "f"(hi));
      } else {
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(h[m]) : "f"(lo), "f"(hi));
      }
    }

    // Stage 2 (xor 2): pack 4 contiguous channels u[0..3]
    uint32_t u[4];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      const uint32_t q = __shfl_xor_sync(FULL, b1 ? h[2 * g] : h[2 * g + 1], 2);
      u[2 * g] = b1 ? q : h[2 * g];
      u[2 * g + 1] = b1 ? h[2 * g + 1] : q;
    }

    // Stage 3 (xor 4): pack 8 contiguous channels z0..z3 for row r_oct = lane & 7
    const uint32_t w0 = __shfl_xor_sync(FULL, b2 ? u[0] : u[2], 4);
    const uint32_t w1 = __shfl_xor_sync(FULL, b2 ? u[1] : u[3], 4);
    const uint32_t z0 = b2 ? w0 : u[0];
    const uint32_t z1 = b2 ? w1 : u[1];
    const uint32_t z2 = b2 ? u[2] : w0;
    const uint32_t z3 = b2 ? u[3] : w1;

    const int row_r = __shfl_sync(FULL, my_row, base_l + r_oct);
    const int bkt_r = PAIR4 ? __shfl_sync(FULL, my_bkt, base_l + r_oct) : 0;
    if (n0 + i + r_oct < cnt && static_cast<uint32_t>(row_r) < static_cast<uint32_t>(band_rows)) {
      uint16_t* const dst = PAIR4 ? (out_u16 + ((size_t)row_r * 4 + bkt_r) * out_stride + ch_off)
                                  : (out_u16 + (size_t)row_r * out_stride + ch_off);
      if constexpr (USE_F16) {
        asm volatile(
            "red.relaxed.gpu.global.L2::cache_hint.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4}, %5;\n"
            ::"l"(dst), "r"(z0), "r"(z1), "r"(z2), "r"(z3), "l"(pol_keep)
            : "memory");
      } else {
        asm volatile(
            "red.relaxed.gpu.global.L2::cache_hint.add.noftz.v4.bf16x2 [%0], {%1, %2, %3, %4}, %5;\n"
            ::"l"(dst), "r"(z0), "r"(z1), "r"(z2), "r"(z3), "l"(pol_keep)
            : "memory");
      }
    }
  }
}

template <int COLS>
__device__ __forceinline__ void epi_down_w4_l2vec_f32(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                      float my_wt, int lane, int ch_base, int band_rows,
                                                      float* __restrict__ out_f, int out_stride,
                                                      uint64_t pol_keep) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  const bool b0 = (lane & 1) != 0;
  const bool b1 = (lane & 2) != 0;
  const int r_in_quad = lane & 3;
  const int ch_off = ch_base + (lane & ~3);
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    if (n0 + i >= cnt) break;
    const int base_l = (n0 + i) & 31;
    const float sc0 = __shfl_sync(FULL, my_wt, base_l + 0);
    const float sc1 = __shfl_sync(FULL, my_wt, base_l + 1);
    const float sc2 = __shfl_sync(FULL, my_wt, base_l + 2);
    const float sc3 = __shfl_sync(FULL, my_wt, base_l + 3);
    const float a0 = __uint_as_float(v[i + 0]) * sc0;
    const float a1 = __uint_as_float(v[i + 1]) * sc1;
    const float a2 = __uint_as_float(v[i + 2]) * sc2;
    const float a3 = __uint_as_float(v[i + 3]) * sc3;

    const float p0 = __shfl_xor_sync(FULL, b0 ? a0 : a1, 1);
    const float p2 = __shfl_xor_sync(FULL, b0 ? a2 : a3, 1);
    const float t0 = b0 ? p0 : a0;
    const float t1 = b0 ? a1 : p0;
    const float t2 = b0 ? p2 : a2;
    const float t3 = b0 ? a3 : p2;

    const float q0 = __shfl_xor_sync(FULL, b1 ? t0 : t2, 2);
    const float q1 = __shfl_xor_sync(FULL, b1 ? t1 : t3, 2);
    const float c0 = b1 ? q0 : t0;
    const float c1 = b1 ? q1 : t1;
    const float c2 = b1 ? t2 : q0;
    const float c3 = b1 ? t3 : q1;

    const int row_r = __shfl_sync(FULL, my_row, base_l + r_in_quad);
    if (n0 + i + r_in_quad < cnt && static_cast<uint32_t>(row_r) < static_cast<uint32_t>(band_rows)) {
      float* const dst = out_f + (size_t)row_r * out_stride + ch_off;
      asm volatile("red.relaxed.gpu.global.L2::cache_hint.add.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
                   ::"l"(dst), "f"(c0), "f"(c1), "f"(c2), "f"(c3), "l"(pol_keep)
                   : "memory");
    }
  }
}
#endif

template <int MODE>
__device__ __forceinline__ void body_down_w4a4_l2vec_v17_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
    const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, int slots,
    void* __restrict__ scratch_ptr, int M_rows, int N, int num_bands, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only,
    const uint8_t* __restrict__ act_q_ptr, int act_q_stride, int discard_act) {
#if TF_THOR_TC
  static_assert((W4_DN13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr bool IS_PAIR4 = (MODE == V17_MODE_PAIR4_F16 || MODE == V17_MODE_PAIR4_BF16);
  constexpr bool IS_F16 = (MODE == V17_MODE_F16 || MODE == V17_MODE_PAIR4_F16);
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  constexpr uint32_t U_CONSUMERS = 2u * (1u + 1u + (uint32_t)W4_DN13_EW);
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN12_SWT + 2 + 2 * DN12_ND + 2 * UQ];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[UQ];

  uint8_t* bmem = smem;
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;
  uint8_t* sfa_sm = wfp4 + DN12_SWT * DN4_MAX_ST * W4_WFP4;
  uint8_t* sfb_sm = sfa_sm + DN12_SWT * DN4_MAX_ST * W4_SFST;

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN12_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN12_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;
  const uint32_t uempty = ufull + 8 * UQ;

  const uint32_t cta = cluster_rank();
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const bool cg_outer = (tpu_override >= 100);
  const int raw_tpu = cg_outer ? (tpu_override - 100) : tpu_override;
  int tpu = (raw_tpu > 0) ? raw_tpu : DN12_TPU_DEFAULT;
  if (tpu > T) tpu = T;
  const int TU = (T + tpu - 1) / tpu;
  const int nb_eff = max(1, min(num_bands, DN12_MAX_BANDS));
  const int b_start = (band_only >= 0) ? band_only : 0;
  const int nb_run = (band_only >= 0) ? ((band_only < nb_eff) ? 1 : 0) : nb_eff;
  const int cg_start = (cg_only >= 0) ? cg_only : 0;
  const int num_cgs = (cg_only >= 0) ? ((cg_only < TU) ? 1 : 0) : TU;
  const int n_epochs = nb_run * num_cgs;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  const int row_lo_tile = (int)(((int64_t)b_start * M_rows) / nb_eff);
  const int row_hi_tile = (b_start + 1 < nb_eff) ? (int)(((int64_t)(b_start + 1) * M_rows) / nb_eff) : M_rows;
  const int band_rows_tile = max(0, row_hi_tile - row_lo_tile);
  const int tile_nt = min(tpu, max(0, T - cg_start * tpu));
  const int out_stride = tile_nt * 128;

  auto decode_unit = [&](int u, BandUnit& un_, int& cg_rel_out) -> bool {
    cg_rel_out = u >> 20;
    const int item_idx = u & 0xFFFFF;
    const int cg = cg_start + cg_rel_out;
    const int4 raw = __ldg(reinterpret_cast<const int4*>(band_items) + item_idx);
    un_.im.e = raw.x;
    un_.im.first = raw.y;
    un_.im.cnt = raw.z;
    un_.band = raw.w;
    un_.t0 = cg * tpu;
    un_.nt = min(tpu, T - un_.t0);
    return (un_.im.cnt > 0 && un_.nt > 0);
  };

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN12_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN13_EW);
    }
    for (int i = 0; i < UQ; ++i) {
      bar_init(ufull + 8 * i, 1);
      bar_init(uempty + 8 * i, U_CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp == W4_DN13_WPROD) {
    if (cta == 0u && lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0, active_epoch = 0;
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b);
        const int hi = __ldg(band_offs + b + 1);
        const int cnt_b = max(0, hi - lo);
        if (cnt_b == 0) continue;
        const int cur_slot = (active_epoch & 1) ? 3 : 0;
        const bool keep_w_across_bands = cg_outer && (b + 1 < nb_eff);
        const int snake_idx = cg_outer ? b : (cg_start + cg_rel);
        for (;;) {
          const int iu = atomicAdd(&dyn_ctr[cur_slot], 1);
          if (iu >= cnt_b) break;
          const int item_idx = (snake_idx & 1) ? (hi - 1 - iu) : (lo + iu);
          const int u = (cg_rel << 20) | item_idx;
          BandUnit un_;
          int cg_rel_unused;
          if (!decode_unit(u, un_, cg_rel_unused)) continue;
          push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, u);
          const Item im = un_.im;
          const int t0 = un_.t0, nt = un_.nt;
          const int nchunks = (im.cnt + 255) >> 8;
          for (int c = 0; c < nchunks; ++c) {
            const uint64_t pol = (keep_w_across_bands || c + 1 < nchunks) ? pol_keep : pol_drop;
            for (int k = 0; k < nt; ++k, ++ih_tile) {
              const int wslot = ih_tile % DN12_SWT;
              bar_wait(wempty + 8 * wslot, ((ih_tile / DN12_SWT) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const int tile = t0 + k;
              const int w_row0 = (im.e * T + tile) * 128;
              const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
              const uint32_t tx_bytes = (uint32_t)(nst * (W4_WFP4 + W4_SFST));
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              for (int st = 0; st < nst; ++st) {
                tma2d_mcast(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u,
                            pol);
              }
              bulk_mcast(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                         (uint32_t)(nst * W4_SFST), fb, 0x3u, pol);
            }
          }
        }
        if (ep + 1 < n_epochs) grid_epoch_barrier_v15(dyn_ctr, active_epoch, n_cl);
        ++active_epoch;
      }
      push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, -1);
    }
  } else if (warp == W4_DN13_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel = 0;
      if (!decode_unit(u, un_, cg_rel)) continue;
      // Keep act_q evict_first when band's act exceeds remaining L2 (saves pinned tile + reduces thrash).
      const bool keep_act = (!cg_outer) && ((cg_start + cg_rel) + 1 < TU) && (band_rows_tile <= 4096);
      const uint64_t pol_act = keep_act ? pol_keep : pol_drop;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane & 15;
          const int half = lane >> 4;
          uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + half) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? ld_l2_256_hint_v4(XSF + (size_t)(c_first + idx) * 32 + half * 16, pol_act)
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
          }
        } else {
          for (int st = 0; st < nst; ++st) {
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + lane;
              sv[g] = (idx < c_cnt)
                          ? ld_l2_256_hint_v4(XSF + (size_t)(c_first + idx) * sf_stride + st * 16, pol_act)
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST;
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
          }
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
        ++ch_idx;
      }
    }
  } else if (warp == W4_DN13_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k, ++ih_tile) {
            const int wslot = ih_tile % DN12_SWT;
            bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
            __syncwarp();
            if (lane == 0) bar_arrive_cluster(mapa_u32(wempty + 8 * wslot, 0u));
          }
          continue;
        }
        const int bslot = ch_idx % DN12_SB;
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di, ++ih_tile) {
          const int db = di % DN12_ND;
          const int wslot = ih_tile % DN12_SWT;
          const int tbank = di & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((di >> 1) & 1) ^ 1);
          bar_wait(wfull + 8 * wslot, (ih_tile / DN12_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
        ++ch_idx;
      }
    }
  } else {
    const int w = warp - W4_DN13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const uint64_t pol_keep = evict_last4();
    const bool do_discard_act = (discard_act != 0) && (act_q_ptr != nullptr) && ((act_q_stride & 127) == 0);
    int di = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale = alpha * W4_ACT_INV_GS;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_row = -1;
        int my_bkt = 0;
        float my_wt = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int p = __ldg(members + c_first + idx);
            const int g_row = div_slots(p, slots);
            my_row = g_row - row_lo_tile;
            if constexpr (IS_PAIR4) {
              const int slot_k = p - g_row * slots;
              my_bkt = (slot_k >> 1) & 3;
            }
            my_wt = __ldg(wts + p) * ascale;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = k * 128 + q * 32;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              if constexpr (MODE == V17_MODE_F32) {
                epi_down_w4_l2vec_f32<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt, lane, ch_base, band_rows_tile,
                                          reinterpret_cast<float*>(scratch_ptr), out_stride, pol_keep);
              } else {
                epi_down_w4_l2vec_16b<16, IS_F16, IS_PAIR4>(v, c0 + 16 * h, c_cnt, my_row, my_wt, my_bkt, lane,
                                                            ch_base, band_rows_tile,
                                                            reinterpret_cast<uint16_t*>(scratch_ptr), out_stride,
                                                            pol_keep);
              }
            }
            if (do_discard_act && (k + 1 == nt) && (q == 0) && (c0 + lane < c_cnt)) {
              const uint8_t* aq_row = act_q_ptr + (size_t)(c_first + c0 + lane) * act_q_stride;
              for (int off = 0; off < act_q_stride; off += 128) v17a_l2_discard_128(aq_row + off);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  if (warp == W4_DN13_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  finish_dyn_ctr_v162(dyn_ctr);
#else
  (void)XSF; (void)sf_stride; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)band_items; (void)band_offs; (void)members; (void)wts; (void)slots;
  (void)scratch_ptr; (void)M_rows; (void)N; (void)num_bands; (void)tmx_fp4;
  (void)tmx_w_fp4; (void)dyn_ctr; (void)tpu_override; (void)cg_only; (void)band_only;
  (void)act_q_ptr; (void)act_q_stride; (void)discard_act;
  __trap();
#endif
}

// V17-v2 Coalesced 128-bit Fold + Optional Deferred Shared Gate + Scoreboard-Safe Post-STG L2 Discard:
//   - MODE 0 (f16):        1x uint4 (8 FP16s = 16B/lane -> 256 cols/warp step!), 128-bit st_cs_u4!
//   - MODE 1 (pair4_f16):  4x uint4 (4 deterministic FP16 buckets summed in FP32!), 128-bit st_cs_u4!
//   - MODE 2 (pair4_bf16): 4x uint4 (4 deterministic BF16 buckets summed in FP32!), 128-bit st_cs_u4!
//   - MODE 3 (f32):        1x float4 (4 FP32s = 16B/lane -> 128 cols/warp step!), 64-bit st_cs_u2!
//   - CRITICAL: All `v17a_l2_discard_128` (`CCTL.E.RML2`) fire STRICTLY AFTER `st_cs` + asm dep + `__syncwarp()`
//     so hardware scoreboards guarantee every `LDG` has landed in registers before its L2 line is discarded!
template <int MODE>
__device__ __forceinline__ void fold_l2vec_bf16_v17_impl(
    void* __restrict__ scratch_ptr, __nv_bfloat16* __restrict__ out_bf16,
    const __nv_bfloat16* __restrict__ shared_bf16, const float* __restrict__ wts, int slots, int row_lo,
    int band_rows, int col_lo, int tile_cols, int N, int do_zero, int do_discard) {
#if TF_THOR_TC
  const uint64_t pol_keep = evict_last4();
  const uint64_t pol_drop = evict_first();
  const uint64_t pol_rd = do_zero ? pol_keep : pol_drop;
#endif
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_cta = blockDim.x >> 5;
  const int r0 = (int)blockIdx.x * warps_per_cta + warp_in_cta;
  const int r_step = (int)gridDim.x * warps_per_cta;
  const bool fold_sh = (shared_bf16 != nullptr);

  if constexpr (MODE == V17_MODE_F32) {
    const int lane4 = lane << 2;
    float* const sc_f = reinterpret_cast<float*>(scratch_ptr);
    for (int r = r0; r < band_rows; r += r_step) {
      float* const s_row = sc_f + (size_t)r * tile_cols;
      const size_t out_off = (size_t)(row_lo + r) * N + col_lo;
      __nv_bfloat16* const o_row = out_bf16 + out_off;
      const __nv_bfloat16* const sh_row = fold_sh ? (shared_bf16 + out_off) : nullptr;
      const float sh_wt = fold_sh ? __ldg(wts + (size_t)(row_lo + r) * slots + (slots - 1)) : 0.0f;
      for (int c0 = 0; c0 < tile_cols; c0 += 128) {
        const int col = c0 + lane4;
        if (col + 3 < tile_cols) {
#if TF_THOR_TC
          const float4 raw = ld_l2_hint_f4(s_row + col, pol_rd);
          uint2 sh_v = make_uint2(0u, 0u);
          if (fold_sh) sh_v = ld_l1na_l2_hint_u2(sh_row + col, pol_drop);
          float f0 = raw.x, f1 = raw.y, f2 = raw.z, f3 = raw.w;
          if (fold_sh) {
            const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.x));
            const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.y));
            f0 = __fmaf_rn(s01.x, sh_wt, f0);
            f1 = __fmaf_rn(s01.y, sh_wt, f1);
            f2 = __fmaf_rn(s23.x, sh_wt, f2);
            f3 = __fmaf_rn(s23.y, sh_wt, f3);
          }
          uint32_t bf0, bf1;
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(f0), "f"(f1));
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(f2), "f"(f3));
          st_cs_u2(o_row + col, bf0, bf1);
          if (do_zero) {
            st_l2_hint_v4_zero(s_row + col, pol_keep);
          }
          if (do_discard) {
            asm volatile("" :: "r"(bf0), "r"(bf1) : "memory");
            __syncwarp();
            if (!do_zero && (lane & 7) == 0) v17a_l2_discard_128(s_row + col);
            if (fold_sh && (lane & 15) == 0) v17a_l2_discard_128(sh_row + col);
          }
#else
          const float4 raw = *reinterpret_cast<const float4*>(s_row + col);
          float f0 = raw.x, f1 = raw.y, f2 = raw.z, f3 = raw.w;
          if (fold_sh) {
            const uint2 sh_v = *reinterpret_cast<const uint2*>(sh_row + col);
            const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.x));
            const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.y));
            f0 = fmaf(s01.x, sh_wt, f0);
            f1 = fmaf(s01.y, sh_wt, f1);
            f2 = fmaf(s23.x, sh_wt, f2);
            f3 = fmaf(s23.y, sh_wt, f3);
          }
          if (do_zero) *reinterpret_cast<uint4*>(s_row + col) = make_uint4(0u, 0u, 0u, 0u);
          o_row[col + 0] = __float2bfloat16_rn(f0);
          o_row[col + 1] = __float2bfloat16_rn(f1);
          o_row[col + 2] = __float2bfloat16_rn(f2);
          o_row[col + 3] = __float2bfloat16_rn(f3);
#endif
        }
      }
    }
  } else {
    constexpr bool IS_PAIR4 = (MODE == V17_MODE_PAIR4_F16 || MODE == V17_MODE_PAIR4_BF16);
    constexpr bool IS_F16 = (MODE == V17_MODE_F16 || MODE == V17_MODE_PAIR4_F16);
    const int lane8 = lane << 3;
    uint16_t* const sc_u16 = reinterpret_cast<uint16_t*>(scratch_ptr);
    auto unpack2 = [&](uint32_t w) -> float2 {
      if constexpr (IS_F16) {
        return __half22float2(*reinterpret_cast<const __half2*>(&w));
      } else {
        return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w));
      }
    };
    for (int r = r0; r < band_rows; r += r_step) {
      const size_t out_off = (size_t)(row_lo + r) * N + col_lo;
      __nv_bfloat16* const o_row = out_bf16 + out_off;
      const __nv_bfloat16* const sh_row = fold_sh ? (shared_bf16 + out_off) : nullptr;
      const float sh_wt = fold_sh ? __ldg(wts + (size_t)(row_lo + r) * slots + (slots - 1)) : 0.0f;
      for (int c0 = 0; c0 < tile_cols; c0 += 256) {
        const int col = c0 + lane8;
        if (col + 7 < tile_cols) {
          float f[8];
          if constexpr (IS_PAIR4) {
            uint16_t* const b0p = sc_u16 + ((size_t)r * 4 + 0) * tile_cols + col;
            uint16_t* const b1p = sc_u16 + ((size_t)r * 4 + 1) * tile_cols + col;
            uint16_t* const b2p = sc_u16 + ((size_t)r * 4 + 2) * tile_cols + col;
            uint16_t* const b3p = sc_u16 + ((size_t)r * 4 + 3) * tile_cols + col;
#if TF_THOR_TC
            const uint4 r0v = ld_l2_hint_u4(b0p, pol_rd);
            const uint4 r1v = ld_l2_hint_u4(b1p, pol_rd);
            const uint4 r2v = ld_l2_hint_u4(b2p, pol_rd);
            const uint4 r3v = ld_l2_hint_u4(b3p, pol_rd);
#else
            const uint4 r0v = *reinterpret_cast<const uint4*>(b0p);
            const uint4 r1v = *reinterpret_cast<const uint4*>(b1p);
            const uint4 r2v = *reinterpret_cast<const uint4*>(b2p);
            const uint4 r3v = *reinterpret_cast<const uint4*>(b3p);
#endif
            const uint32_t a0[4] = {r0v.x, r0v.y, r0v.z, r0v.w};
            const uint32_t a1[4] = {r1v.x, r1v.y, r1v.z, r1v.w};
            const uint32_t a2[4] = {r2v.x, r2v.y, r2v.z, r2v.w};
            const uint32_t a3[4] = {r3v.x, r3v.y, r3v.z, r3v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 p0 = unpack2(a0[k]);
              const float2 p1 = unpack2(a1[k]);
              const float2 p2 = unpack2(a2[k]);
              const float2 p3 = unpack2(a3[k]);
              f[2 * k + 0] = (p0.x + p1.x) + (p2.x + p3.x);
              f[2 * k + 1] = (p0.y + p1.y) + (p2.y + p3.y);
            }
            uint4 sh_v = make_uint4(0u, 0u, 0u, 0u);
            if (fold_sh) {
#if TF_THOR_TC
              sh_v = ld_l1na_l2_hint_u4(sh_row + col, pol_drop);
#else
              sh_v = *reinterpret_cast<const uint4*>(sh_row + col);
#endif
              const uint32_t sw[4] = {sh_v.x, sh_v.y, sh_v.z, sh_v.w};
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[k]));
                f[2 * k + 0] = __fmaf_rn(s2.x, sh_wt, f[2 * k + 0]);
                f[2 * k + 1] = __fmaf_rn(s2.y, sh_wt, f[2 * k + 1]);
              }
            }
#if TF_THOR_TC
            uint32_t bf0, bf1, bf2, bf3;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(f[0]), "f"(f[1]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(f[2]), "f"(f[3]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf2) : "f"(f[4]), "f"(f[5]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf3) : "f"(f[6]), "f"(f[7]));
            st_cs_u4(o_row + col, bf0, bf1, bf2, bf3);
            if (do_zero) {
              st_l2_hint_v4_zero(b0p, pol_keep);
              st_l2_hint_v4_zero(b1p, pol_keep);
              st_l2_hint_v4_zero(b2p, pol_keep);
              st_l2_hint_v4_zero(b3p, pol_keep);
            }
            if (do_discard) {
              asm volatile("" :: "r"(bf0), "r"(bf1), "r"(bf2), "r"(bf3) : "memory");
              __syncwarp();
              if (!do_zero && (lane & 7) == 0) {
                v17a_l2_discard_128(b0p);
                v17a_l2_discard_128(b1p);
                v17a_l2_discard_128(b2p);
                v17a_l2_discard_128(b3p);
              }
              if (fold_sh && (lane & 7) == 0) v17a_l2_discard_128(sh_row + col);
            }
#else
            if (do_zero) {
              *reinterpret_cast<uint4*>(b0p) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(b1p) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(b2p) = make_uint4(0u, 0u, 0u, 0u);
              *reinterpret_cast<uint4*>(b3p) = make_uint4(0u, 0u, 0u, 0u);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) o_row[col + k] = __float2bfloat16_rn(f[k]);
#endif
          } else {
            uint16_t* const sp = sc_u16 + (size_t)r * tile_cols + col;
#if TF_THOR_TC
            const uint4 rv = ld_l2_hint_u4(sp, pol_rd);
#else
            const uint4 rv = *reinterpret_cast<const uint4*>(sp);
#endif
            const uint32_t rw[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 p2 = unpack2(rw[k]);
              f[2 * k + 0] = p2.x;
              f[2 * k + 1] = p2.y;
            }
            if (fold_sh) {
#if TF_THOR_TC
              const uint4 sh_v = ld_l1na_l2_hint_u4(sh_row + col, pol_drop);
#else
              const uint4 sh_v = *reinterpret_cast<const uint4*>(sh_row + col);
#endif
              const uint32_t sw[4] = {sh_v.x, sh_v.y, sh_v.z, sh_v.w};
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[k]));
                f[2 * k + 0] = __fmaf_rn(s2.x, sh_wt, f[2 * k + 0]);
                f[2 * k + 1] = __fmaf_rn(s2.y, sh_wt, f[2 * k + 1]);
              }
            }
#if TF_THOR_TC
            uint32_t bf0, bf1, bf2, bf3;
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(f[0]), "f"(f[1]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(f[2]), "f"(f[3]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf2) : "f"(f[4]), "f"(f[5]));
            asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf3) : "f"(f[6]), "f"(f[7]));
            st_cs_u4(o_row + col, bf0, bf1, bf2, bf3);
            if (do_zero) {
              st_l2_hint_v4_zero(sp, pol_keep);
            }
            if (do_discard) {
              asm volatile("" :: "r"(bf0), "r"(bf1), "r"(bf2), "r"(bf3) : "memory");
              __syncwarp();
              if (!do_zero && (lane & 7) == 0) v17a_l2_discard_128(sp);
              if (fold_sh && (lane & 7) == 0) v17a_l2_discard_128(sh_row + col);
            }
#else
            if (do_zero) *reinterpret_cast<uint4*>(sp) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
            for (int k = 0; k < 8; ++k) o_row[col + k] = __float2bfloat16_rn(f[k]);
#endif
          }
        }
      }
    }
  }
}


// ==============================================================================================================
// V18 Track 1: 100% Deterministic W-Resident-SMEM 128-bit Vector L2-Folded MoE S2 (`TF_THOR_V18_MOE_S2_DET=1`):
//   - `V18_DET_V4F32`: 21-bit exact integer fixed-point [-2^20,+2^20] inside hardware 128-bit `red.add.v4.f32`
//                      (sum of <=8 experts <= 2^23 < 2^24 => ZERO IEEE-754 rounding => 100% associative DET!).
//                      2-step butterfly (xor 1, xor 2) emits 4 full 128B cache-line REDG.F32x4 per warp.
//   - `V18_DET_V4F16`: 2 B/elem exact integer fixed-point [-256,+256] inside hardware 128-bit `red.add.noftz.v4.f16x2`
//                      (sum of <=8 experts <= 2048 = 2^11 => ZERO IEEE-754 rounding => 100% associative DET!).
//   - W-Resident SMEM (`DN18_SWT=4`, 216 KiB): loads W2 ONCE per expert (`evict_first`, 0 L2 pollution),
//     hitting 1.019x V_irred DRAM reads and 0.06 MB DRAM writes (zero Y16 bounce!).
//   - Clean Combiner handoff: `fold_v18_det_bf16_impl` supports `l2hot_out` (`evict_last` Y_sum) + separable
//     per-tile consumer callback (`runW4A4V18DetStage2WithConsumer`) for Worker B's fused `hc_wb_moe_sum`.
// ==============================================================================================================
constexpr int V18_DET_V4F32 = 0;
constexpr int V18_DET_V4F16 = 1;
constexpr float V18_F32INT_CLAMP = 1048576.0f;  // 2^20 -> 8 * 2^20 = 2^23 < 2^24 (0 FP32 rounding -> 100% DET!)
constexpr float V18_F16INT_CLAMP = 256.0f;      // 2^8  -> 8 * 256  = 2048 = 2^11 (0 FP16 rounding -> 100% DET!)

#if TF_THOR_TC
template <int COLS>
__device__ __forceinline__ void epi_down_w4_v18_v4f32(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                      float my_wt_q, int lane, int ch_base, int band_rows,
                                                      float* __restrict__ out_f32, int out_stride,
                                                      uint64_t pol_keep) {
  static_assert((COLS & 3) == 0, "COLS must be multiple of 4");
  const bool b0 = (lane & 1) != 0;
  const bool b1 = (lane & 2) != 0;
  const int grp4 = lane & 3;
  const int col4 = ch_base + (lane & ~3);
#pragma unroll
  for (int i = 0; i < COLS; i += 4) {
    if (n0 + i >= cnt) break;
    const int base_l = (n0 + i) & 31;
    const float sc0 = __shfl_sync(FULL, my_wt_q, base_l + 0);
    const float sc1 = __shfl_sync(FULL, my_wt_q, base_l + 1);
    const float sc2 = __shfl_sync(FULL, my_wt_q, base_l + 2);
    const float sc3 = __shfl_sync(FULL, my_wt_q, base_l + 3);
    const float f0 = rintf(fminf(fmaxf(__uint_as_float(v[i + 0]) * sc0, -V18_F32INT_CLAMP), V18_F32INT_CLAMP)) + 0.0f;
    const float f1 = rintf(fminf(fmaxf(__uint_as_float(v[i + 1]) * sc1, -V18_F32INT_CLAMP), V18_F32INT_CLAMP)) + 0.0f;
    const float f2 = rintf(fminf(fmaxf(__uint_as_float(v[i + 2]) * sc2, -V18_F32INT_CLAMP), V18_F32INT_CLAMP)) + 0.0f;
    const float f3 = rintf(fminf(fmaxf(__uint_as_float(v[i + 3]) * sc3, -V18_F32INT_CLAMP), V18_F32INT_CLAMP)) + 0.0f;

    const float s01 = __shfl_xor_sync(FULL, b0 ? f0 : f1, 1);
    const float x0 = b0 ? s01 : f0;
    const float x1 = b0 ? f1 : s01;
    const float s23 = __shfl_xor_sync(FULL, b0 ? f2 : f3, 1);
    const float x2 = b0 ? s23 : f2;
    const float x3 = b0 ? f3 : s23;

    const float r0 = __shfl_xor_sync(FULL, b1 ? x0 : x2, 2);
    const float r1 = __shfl_xor_sync(FULL, b1 ? x1 : x3, 2);
    const float y0 = b1 ? r0 : x0;
    const float y1 = b1 ? r1 : x1;
    const float y2 = b1 ? x2 : r0;
    const float y3 = b1 ? x3 : r1;

    const int r_idx = n0 + i + grp4;
    const int row_r = __shfl_sync(FULL, my_row, base_l + grp4);
    if (r_idx < cnt && static_cast<uint32_t>(row_r) < static_cast<uint32_t>(band_rows)) {
      float* const dst = out_f32 + (size_t)row_r * out_stride + col4;
      asm volatile("red.relaxed.gpu.global.L2::cache_hint.add.v4.f32 [%0], {%1, %2, %3, %4}, %5;\n"
                   ::"l"(dst), "f"(y0), "f"(y1), "f"(y2), "f"(y3), "l"(pol_keep)
                   : "memory");
    }
  }
}

template <int COLS>
__device__ __forceinline__ void epi_down_w4_v18_v4f16(const uint32_t (&v)[COLS], int n0, int cnt, int my_row,
                                                      float my_wt_q, int lane, int ch_base, int band_rows,
                                                      uint32_t* __restrict__ out_h2, int out_stride_h2,
                                                      uint64_t pol_keep) {
  static_assert((COLS & 7) == 0, "COLS must be multiple of 8");
  const bool b0 = (lane & 1) != 0;
  const bool b1 = (lane & 2) != 0;
  const bool b2 = (lane & 4) != 0;
  const int grp8 = lane & 7;
  const int col_h2 = (ch_base >> 1) + ((lane & ~7) >> 1);
#pragma unroll
  for (int i = 0; i < COLS; i += 8) {
    if (n0 + i >= cnt) break;
    const int base_l = (n0 + i) & 31;
    uint32_t p[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const float sc0 = __shfl_sync(FULL, my_wt_q, base_l + 2 * pair + 0);
      const float sc1 = __shfl_sync(FULL, my_wt_q, base_l + 2 * pair + 1);
      const float f0 =
          rintf(fminf(fmaxf(__uint_as_float(v[i + 2 * pair + 0]) * sc0, -V18_F16INT_CLAMP), V18_F16INT_CLAMP)) + 0.0f;
      const float f1 =
          rintf(fminf(fmaxf(__uint_as_float(v[i + 2 * pair + 1]) * sc1, -V18_F16INT_CLAMP), V18_F16INT_CLAMP)) + 0.0f;
      const float o = __shfl_xor_sync(FULL, b0 ? f0 : f1, 1);
      const float lo = b0 ? o : f0;
      const float hi = b0 ? f1 : o;
      uint32_t h2;
      asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(h2) : "f"(lo), "f"(hi));
      p[pair] = h2;
    }
    const uint32_t s01 = __shfl_xor_sync(FULL, b1 ? p[0] : p[1], 2);
    const uint32_t x0 = b1 ? s01 : p[0];
    const uint32_t x1 = b1 ? p[1] : s01;
    const uint32_t s23 = __shfl_xor_sync(FULL, b1 ? p[2] : p[3], 2);
    const uint32_t x2 = b1 ? s23 : p[2];
    const uint32_t x3 = b1 ? p[3] : s23;

    const uint32_t r0 = __shfl_xor_sync(FULL, b2 ? x0 : x2, 4);
    const uint32_t r1 = __shfl_xor_sync(FULL, b2 ? x1 : x3, 4);
    const uint32_t y0 = b2 ? r0 : x0;
    const uint32_t y1 = b2 ? r1 : x1;
    const uint32_t y2 = b2 ? x2 : r0;
    const uint32_t y3 = b2 ? x3 : r1;

    const int r_idx = n0 + i + grp8;
    const int row_r = __shfl_sync(FULL, my_row, base_l + grp8);
    if (r_idx < cnt && static_cast<uint32_t>(row_r) < static_cast<uint32_t>(band_rows)) {
      uint32_t* const dst = out_h2 + (size_t)row_r * out_stride_h2 + col_h2;
      asm volatile("red.relaxed.gpu.global.L2::cache_hint.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4}, %5;\n"
                   ::"l"(dst), "r"(y0), "r"(y1), "r"(y2), "r"(y3), "l"(pol_keep)
                   : "memory");
    }
  }
}
#endif

template <int MODE>
__device__ __forceinline__ void body_down_w4a4_v18_det_impl(
    const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
    const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
    const int* __restrict__ band_offs, const int* __restrict__ members, const float* __restrict__ wts, int slots,
    void* __restrict__ scratch_ptr, int M_rows, int N, int num_bands, const CUtensorMap* tmx_fp4,
    const CUtensorMap* tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override, int cg_only, int band_only,
    const uint8_t* __restrict__ act_q_ptr, int act_q_stride, int discard_act, float q_scale) {
#if TF_THOR_TC
  static_assert((W4_DN13_EPI0 & 3) == 0, "tcgen05 TMEM requires EPI warp_id % 4 == quarter");
  constexpr int CW = W4_N / 4;
  constexpr int UQ = 64;
  constexpr uint32_t U_CONSUMERS = 2u * (1u + 1u + (uint32_t)W4_DN13_EW);
  extern __shared__ __align__(1024) uint8_t smem[];
  __shared__ __align__(8) uint64_t bars[2 * DN12_SB + 2 * DN18_SWT + 2 + 2 * DN12_ND + 2 * UQ];
  __shared__ uint32_t tslot;
  __shared__ int u_ring[UQ];

  uint8_t* bmem = smem;
  uint8_t* wfp4 = bmem + DN12_SB * DN4_MAX_ST * W4_BFP4;
  uint8_t* sfa_sm = wfp4 + DN18_SWT * DN4_MAX_ST * W4_WFP4;
  uint8_t* sfb_sm = sfa_sm + DN18_SWT * DN4_MAX_ST * W4_SFST;

  const uint32_t bfull = su32(&bars[0]);
  const uint32_t bempty = bfull + 8 * DN12_SB;
  const uint32_t wfull = bempty + 8 * DN12_SB;
  const uint32_t wempty = wfull + 8 * DN18_SWT;
  const uint32_t tsfa_empty = wempty + 8 * DN18_SWT;
  const uint32_t dfull = tsfa_empty + 8 * 2;
  const uint32_t dempty = dfull + 8 * DN12_ND;
  const uint32_t ufull = dempty + 8 * DN12_ND;
  const uint32_t uempty = ufull + 8 * UQ;

  const uint32_t cta = cluster_rank();
  const int n_cl = max(1, (int)(gridDim.x >> 1));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int T = NB / 4;
  const bool cg_outer = (tpu_override >= 100);
  const int raw_tpu = cg_outer ? (tpu_override - 100) : tpu_override;
  int tpu = (raw_tpu > 0) ? raw_tpu : DN12_TPU_DEFAULT;
  if (tpu > T) tpu = T;
  const int TU = (T + tpu - 1) / tpu;
  const int nb_eff = max(1, min(num_bands, DN12_MAX_BANDS));
  const int b_start = (band_only >= 0) ? band_only : 0;
  const int nb_run = (band_only >= 0) ? ((band_only < nb_eff) ? 1 : 0) : nb_eff;
  const int cg_start = (cg_only >= 0) ? cg_only : 0;
  const int num_cgs = (cg_only >= 0) ? ((cg_only < TU) ? 1 : 0) : TU;
  const int n_epochs = nb_run * num_cgs;
  const int nst = (KG + W4_KG_ST - 1) / W4_KG_ST;
  if (nst > DN4_MAX_ST) return;

  const int row_lo_tile = (int)(((int64_t)b_start * M_rows) / nb_eff);
  const int row_hi_tile = (b_start + 1 < nb_eff) ? (int)(((int64_t)(b_start + 1) * M_rows) / nb_eff) : M_rows;
  const int band_rows_tile = max(0, row_hi_tile - row_lo_tile);
  const int tile_nt = min(tpu, max(0, T - cg_start * tpu));
  const int out_stride = tile_nt * 128;

  auto decode_unit = [&](int u, BandUnit& un_, int& cg_rel_out) -> bool {
    cg_rel_out = u >> 20;
    const int item_idx = u & 0xFFFFF;
    const int cg = cg_start + cg_rel_out;
    const int4 raw = __ldg(reinterpret_cast<const int4*>(band_items) + item_idx);
    un_.im.e = raw.x;
    un_.im.first = raw.y;
    un_.im.cnt = raw.z;
    un_.band = raw.w;
    un_.t0 = cg * tpu;
    un_.nt = min(tpu, T - un_.t0);
    return (un_.im.cnt > 0 && un_.nt > 0);
  };

  if (threadIdx.x == 0) {
    for (int i = 0; i < DN12_SB; ++i) {
      bar_init(bfull + 8 * i, 2);
      bar_init(bempty + 8 * i, 1);
    }
    for (int i = 0; i < DN18_SWT; ++i) {
      bar_init(wfull + 8 * i, 1);
      bar_init(wempty + 8 * i, 2);
    }
    for (int i = 0; i < 2; ++i) bar_init(tsfa_empty + 8 * i, 1);
    for (int i = 0; i < DN12_ND; ++i) {
      bar_init(dfull + 8 * i, 1);
      bar_init(dempty + 8 * i, W4_DN13_EW);
    }
    for (int i = 0; i < UQ; ++i) {
      bar_init(ufull + 8 * i, 1);
      bar_init(uempty + 8 * i, U_CONSUMERS);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == W4_DN13_MMAW) {
    tm_alloc(su32(&tslot), TCOLS);
    tm_relinquish();
  }
  tc_before();
  cluster_sync();
  tc_after();
  const uint32_t tb = tslot;
  const uint32_t td_base = tb;
  const uint32_t tsfb_base = tb + 384;
  const uint32_t tsfa_base = tb + 448;

  if (warp == W4_DN13_WPROD) {
    if (cta == 0u && lane == 0) {
      const uint64_t pol_keep = evict_last4();
      const uint64_t pol_drop = evict_first();
      int ih_tile = 0, seq = 0, active_epoch = 0;
      for (int ep = 0; ep < n_epochs; ++ep) {
        const int b_rel = cg_outer ? (ep % nb_run) : (ep / num_cgs);
        const int cg_rel = cg_outer ? (ep / nb_run) : (ep % num_cgs);
        const int b = b_start + b_rel;
        const int lo = __ldg(band_offs + b);
        const int hi = __ldg(band_offs + b + 1);
        const int cnt_b = max(0, hi - lo);
        if (cnt_b == 0) continue;
        const int cur_slot = (active_epoch & 1) ? 3 : 0;
        const bool keep_w_across_bands = cg_outer && (b + 1 < nb_eff);
        const int snake_idx = cg_outer ? b : (cg_start + cg_rel);
        for (;;) {
          const int iu = atomicAdd(&dyn_ctr[cur_slot], 1);
          if (iu >= cnt_b) break;
          const int item_idx = (snake_idx & 1) ? (hi - 1 - iu) : (lo + iu);
          const int u = (cg_rel << 20) | item_idx;
          BandUnit un_;
          int cg_rel_unused;
          if (!decode_unit(u, un_, cg_rel_unused)) continue;
          push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, u);
          const Item im = un_.im;
          const int t0 = un_.t0, nt = un_.nt;
          const int nchunks = (im.cnt + 255) >> 8;
          const bool w_res = (nt <= DN18_SWT);
          const int outer_c = w_res ? 1 : nchunks;
          for (int c = 0; c < outer_c; ++c) {
            const uint64_t pol = (keep_w_across_bands || (!w_res && c + 1 < nchunks)) ? pol_keep : pol_drop;
            for (int k = 0; k < nt; ++k, ++ih_tile) {
              const int wslot = ih_tile % DN18_SWT;
              bar_wait(wempty + 8 * wslot, ((ih_tile / DN18_SWT) & 1) ^ 1);
              const uint32_t fb = wfull + 8 * wslot;
              const int tile = t0 + k;
              const int w_row0 = (im.e * T + tile) * 128;
              const size_t sfa_tile_off = ((size_t)im.e * T + tile) * nst;
              const uint32_t tx_bytes = (uint32_t)(nst * (W4_WFP4 + W4_SFST));
              bar_expect_cluster(mapa_u32(fb, 0u), tx_bytes);
              bar_expect_cluster(mapa_u32(fb, 1u), tx_bytes);
              for (int st = 0; st < nst; ++st) {
                tma2d_mcast(su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4), tmx_w_fp4, st * 128, w_row0, fb, 0x3u,
                            pol);
              }
              bulk_mcast(su32(sfa_sm + wslot * DN4_MAX_ST * W4_SFST), W_sfa + sfa_tile_off * W4_SFST,
                         (uint32_t)(nst * W4_SFST), fb, 0x3u, pol);
            }
          }
        }
        if (ep + 1 < n_epochs) grid_epoch_barrier_v15(dyn_ctr, active_epoch, n_cl);
        ++active_epoch;
      }
      push_dyn_u_cluster_safe<UQ>(u_ring, ufull, uempty, seq, -1);
    }
  } else if (warp == W4_DN13_BPROD) {
    const uint64_t pol_keep = evict_last4();
    const uint64_t pol_drop = evict_first();
    const bool contig_32b = (nst == 2 && sf_stride == 32);
    int ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel = 0;
      if (!decode_unit(u, un_, cg_rel)) continue;
      const bool keep_act = (!cg_outer) && ((cg_start + cg_rel) + 1 < TU) && (band_rows_tile <= 4096);
      const uint64_t pol_act = keep_act ? pol_keep : pol_drop;
      const Item im = un_.im;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int bslot = ch_idx % DN12_SB;
        bar_wait(bempty + 8 * bslot, ((ch_idx / DN12_SB) & 1) ^ 1);
        if (lane == 0) {
          bar_expect(bfull + 8 * bslot, (uint32_t)(nst * W4_BFP4));
          for (int st = 0; st < nst; ++st) {
            const uint32_t dst = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
            tma2d_hint4(dst, tmx_fp4, st * 128, c_first, bfull + 8 * bslot, pol_act);
          }
        }
        if (contig_32b) {
          const int j = lane & 15;
          const int half = lane >> 4;
          uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + half) * W4_SFST;
#pragma unroll
          for (int p_hi = 0; p_hi < 2; ++p_hi) {
            const int row_in_q = p_hi * 16 + j;
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + row_in_q;
              sv[g] = (idx < c_cnt)
                          ? ld_l2_256_hint_v4(XSF + (size_t)(c_first + idx) * 32 + half * 16, pol_act)
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + row_in_q * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + row_in_q * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + row_in_q * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + row_in_q * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
          }
        } else {
          for (int st = 0; st < nst; ++st) {
            uint4 sv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              const int idx = g * 32 + lane;
              sv[g] = (idx < c_cnt)
                          ? ld_l2_256_hint_v4(XSF + (size_t)(c_first + idx) * sf_stride + st * 16, pol_act)
                          : make_uint4(0u, 0u, 0u, 0u);
            }
            uint8_t* const sdst = sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST;
            *reinterpret_cast<uint4*>(sdst + 0 * 512 + lane * 16) = make_uint4(sv[0].x, sv[1].x, sv[2].x, sv[3].x);
            *reinterpret_cast<uint4*>(sdst + 1 * 512 + lane * 16) = make_uint4(sv[0].y, sv[1].y, sv[2].y, sv[3].y);
            *reinterpret_cast<uint4*>(sdst + 2 * 512 + lane * 16) = make_uint4(sv[0].z, sv[1].z, sv[2].z, sv[3].z);
            *reinterpret_cast<uint4*>(sdst + 3 * 512 + lane * 16) = make_uint4(sv[0].w, sv[1].w, sv[2].w, sv[3].w);
          }
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(bfull + 8 * bslot);
        ++ch_idx;
      }
    }
  } else if (warp == W4_DN13_MMAW) {
    int ih_tile = 0, di = 0, ch_idx = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const int nchunks = (im.cnt + 255) >> 8;
      const bool w_res = (nt <= DN18_SWT);
      const int unit_ih0 = ih_tile;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) {
          for (int k = 0; k < nt; ++k) {
            const int w_idx = w_res ? (unit_ih0 + k) : (ih_tile++);
            const int wslot = w_idx % DN18_SWT;
            if (!w_res || c == 0) bar_wait(wfull + 8 * wslot, (w_idx / DN18_SWT) & 1);
            if (!w_res || c + 1 == nchunks) commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          }
          continue;
        }
        const int bslot = ch_idx % DN12_SB;
        const uint32_t nm = (uint32_t)max(16, (c_cnt + 15) & ~15);
        const uint32_t idesc = idesc_nvf4(nm);
        bar_wait(bfull + 8 * bslot, (ch_idx / DN12_SB) & 1);
        tc_after();
        for (int st = 0; st < nst; ++st) {
          const uint32_t sfb_s = su32(sfb_sm + (bslot * DN4_MAX_ST + st) * W4_SFST);
          const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
#pragma unroll
          for (int s = 0; s < 4; ++s) cp_sf_e(tsfb + s * 4, sdesc_sf(sfb_s + s * 512));
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          const int w_idx = w_res ? (unit_ih0 + k) : (ih_tile++);
          const int wslot = w_idx % DN18_SWT;
          const int tbank = di & 1;
          bar_wait(dempty + 8 * db, ((di / DN12_ND) & 1) ^ 1);
          bar_wait(tsfa_empty + 8 * tbank, ((di >> 1) & 1) ^ 1);
          if (!w_res || c == 0) bar_wait(wfull + 8 * wslot, (w_idx / DN18_SWT) & 1);
          tc_after();
          const uint32_t dcol = td_base + (uint32_t)(db * W4_N);
          for (int st = 0; st < nst; ++st) {
            const uint32_t sfa_s = su32(sfa_sm + (wslot * DN4_MAX_ST + st) * W4_SFST);
            const uint32_t tsfa = tsfa_base + (tbank * DN4_MAX_ST + st) * 16;
            const uint32_t tsfb = tsfb_base + (bslot * DN4_MAX_ST + st) * 16;
            const uint32_t as = su32(wfp4 + (wslot * DN4_MAX_ST + st) * W4_WFP4);
            const uint32_t bs = su32(bmem + (bslot * DN4_MAX_ST + st) * W4_BFP4);
#pragma unroll
            for (int s = 0; s < 4; ++s) {
              cp_sf_e(tsfa + s * 4, sdesc_sf(sfa_s + s * 512));
              mma_nvf4_e(dcol, sdesc128(as + s * 32), sdesc128(bs + s * 32), idesc, tsfa + s * 4, tsfb + s * 4,
                         (st | s) != 0);
            }
          }
          if (!w_res || c + 1 == nchunks) commit_e(mapa_u32(wempty + 8 * wslot, 0u));
          commit_e(tsfa_empty + 8 * tbank);
          commit_e(dfull + 8 * db);
        }
        commit_e(bempty + 8 * bslot);
        ++ch_idx;
      }
      if (w_res) ih_tile += nt;
    }
  } else {
    const int w = warp - W4_DN13_EPI0, q = w & 3, sub = w >> 2;
    const uint32_t dlane = td_base + ((uint32_t)(32 * q) << 16);
    const int c0 = sub * CW;
    const uint64_t pol_keep = evict_last4();
    const bool do_discard_act = (discard_act != 0) && (act_q_ptr != nullptr) && ((act_q_stride & 127) == 0);
    int di = 0, seq = 0;
    for (;;) {
      const int u = next_dyn_u_safe<UQ>(u_ring, ufull, uempty, seq, lane);
      if (u < 0) break;
      BandUnit un_;
      int cg_rel_unused;
      if (!decode_unit(u, un_, cg_rel_unused)) continue;
      const Item im = un_.im;
      const int nt = un_.nt;
      const float alpha = __ldg(scale + im.e);
      const float ascale_q = alpha * W4_ACT_INV_GS * q_scale;
      const int nchunks = (im.cnt + 255) >> 8;
      for (int c = 0; c < nchunks; ++c) {
        int c_first, c_cnt;
        cluster_chunk_split(im.first, im.cnt, c, cta, c_first, c_cnt);
        if (c_cnt <= 0) continue;
        const int nm = max(16, (c_cnt + 15) & ~15);
        int my_row = -1;
        float my_wt_q = 0.0f;
        if (c0 < nm) {
          const int idx = c0 + lane;
          if (idx < c_cnt) {
            const int p = __ldg(members + c_first + idx);
            const int g_row = div_slots(p, slots);
            my_row = g_row - row_lo_tile;
            my_wt_q = __ldg(wts + p) * ascale_q;
          }
        }
        for (int k = 0; k < nt; ++k, ++di) {
          const int db = di % DN12_ND;
          bar_wait(dfull + 8 * db, (di / DN12_ND) & 1);
          tc_after();
          if (c0 < nm) {
            const int ch_base = k * 128 + q * 32;
#pragma unroll
            for (int h = 0; h < CW / 16; ++h) {
              uint32_t v[16];
              ld32x32x16(dlane + (uint32_t)(db * W4_N + c0 + 16 * h), v);
              if (h + 1 == CW / 16) {
                tc_before();
                __syncwarp();
                if (lane == 0) bar_arrive(dempty + 8 * db);
              }
              if constexpr (MODE == V18_DET_V4F32) {
                epi_down_w4_v18_v4f32<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt_q, lane, ch_base, band_rows_tile,
                                          reinterpret_cast<float*>(scratch_ptr), out_stride, pol_keep);
              } else {
                epi_down_w4_v18_v4f16<16>(v, c0 + 16 * h, c_cnt, my_row, my_wt_q, lane, ch_base, band_rows_tile,
                                          reinterpret_cast<uint32_t*>(scratch_ptr), out_stride >> 1, pol_keep);
              }
            }
            if (do_discard_act && (k + 1 == nt) && (q == 0) && (c0 + lane < c_cnt)) {
              const uint8_t* aq_row = act_q_ptr + (size_t)(c_first + c0 + lane) * act_q_stride;
              for (int off = 0; off < act_q_stride; off += 128) v17a_l2_discard_128(aq_row + off);
            }
          } else {
            tc_before();
            __syncwarp();
            if (lane == 0) bar_arrive(dempty + 8 * db);
          }
        }
      }
    }
  }
  tc_before();
  cluster_sync();
  if (warp == W4_DN13_MMAW) {
    __syncwarp();
    tc_after();
    tm_dealloc(tb, TCOLS);
  }
  finish_dyn_ctr_v162(dyn_ctr);
#else
  (void)XSF; (void)sf_stride; (void)W_sfa; (void)scale; (void)KG; (void)NB;
  (void)band_items; (void)band_offs; (void)members; (void)wts; (void)slots;
  (void)scratch_ptr; (void)M_rows; (void)N; (void)num_bands; (void)tmx_fp4;
  (void)tmx_w_fp4; (void)dyn_ctr; (void)tpu_override; (void)cg_only; (void)band_only;
  (void)act_q_ptr; (void)act_q_stride; (void)discard_act; (void)q_scale;
  __trap();
#endif
}

template <int MODE>
__device__ __forceinline__ void fold_v18_det_bf16_impl(
    void* __restrict__ scratch_ptr, __nv_bfloat16* __restrict__ out_bf16,
    const __nv_bfloat16* __restrict__ shared_bf16, const float* __restrict__ wts, int slots, int row_lo,
    int band_rows, int col_lo, int tile_cols, int N, int do_zero, int do_discard, int l2hot_out, float inv_q_scale) {
#if TF_THOR_TC
  const uint64_t pol_keep = evict_last4();
  const uint64_t pol_drop = evict_first();
  const uint64_t pol_rd = do_zero ? pol_keep : pol_drop;
#endif
  const int warp_in_cta = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int warps_per_cta = blockDim.x >> 5;
  const int r0 = (int)blockIdx.x * warps_per_cta + warp_in_cta;
  const int r_step = (int)gridDim.x * warps_per_cta;
  const bool fold_sh = (shared_bf16 != nullptr);

  if constexpr (MODE == V18_DET_V4F32) {
    const int lane4 = lane << 2;
    float* const sc_f = reinterpret_cast<float*>(scratch_ptr);
    for (int r = r0; r < band_rows; r += r_step) {
      float* const s_row = sc_f + (size_t)r * tile_cols;
      const size_t out_off = (size_t)(row_lo + r) * N + col_lo;
      __nv_bfloat16* const o_row = out_bf16 + out_off;
      const __nv_bfloat16* const sh_row = fold_sh ? (shared_bf16 + out_off) : nullptr;
      const float sh_wt = fold_sh ? __ldg(wts + (size_t)(row_lo + r) * slots + (slots - 1)) : 0.0f;
      for (int c0 = 0; c0 < tile_cols; c0 += 128) {
        const int col = c0 + lane4;
        if (col + 3 < tile_cols) {
#if TF_THOR_TC
          const uint4 raw = ld_l2_hint_u4(s_row + col, pol_rd);
          uint2 sh_v = make_uint2(0u, 0u);
          if (fold_sh) sh_v = ld_l1na_l2_hint_u2(sh_row + col, pol_drop);
          float f0 = __uint_as_float(raw.x) * inv_q_scale;
          float f1 = __uint_as_float(raw.y) * inv_q_scale;
          float f2 = __uint_as_float(raw.z) * inv_q_scale;
          float f3 = __uint_as_float(raw.w) * inv_q_scale;
          if (fold_sh) {
            const float2 s01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.x));
            const float2 s23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sh_v.y));
            f0 = __fmaf_rn(s01.x, sh_wt, f0);
            f1 = __fmaf_rn(s01.y, sh_wt, f1);
            f2 = __fmaf_rn(s23.x, sh_wt, f2);
            f3 = __fmaf_rn(s23.y, sh_wt, f3);
          }
          uint32_t bf0, bf1;
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(f0), "f"(f1));
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(f2), "f"(f3));
          if (l2hot_out)
            st_l2_hint_u2(o_row + col, bf0, bf1, pol_keep);
          else
            st_cs_u2(o_row + col, bf0, bf1);
          if (do_zero) st_l2_hint_v4_zero(s_row + col, pol_keep);
          if (do_discard) {
            asm volatile("" :: "r"(bf0), "r"(bf1) : "memory");
            __syncwarp();
            if (!do_zero && (lane & 7) == 0) v17a_l2_discard_128(s_row + col);
            if (fold_sh && (lane & 15) == 0) v17a_l2_discard_128(sh_row + col);
          }
#else
          (void)l2hot_out;
          const float4 raw = *reinterpret_cast<const float4*>(s_row + col);
          if (do_zero) *reinterpret_cast<uint4*>(s_row + col) = make_uint4(0u, 0u, 0u, 0u);
          o_row[col + 0] = __float2bfloat16_rn(raw.x * inv_q_scale);
          o_row[col + 1] = __float2bfloat16_rn(raw.y * inv_q_scale);
          o_row[col + 2] = __float2bfloat16_rn(raw.z * inv_q_scale);
          o_row[col + 3] = __float2bfloat16_rn(raw.w * inv_q_scale);
#endif
        }
      }
    }
  } else {
    const int lane8 = lane << 3;
    uint16_t* const sc_u16 = reinterpret_cast<uint16_t*>(scratch_ptr);
    for (int r = r0; r < band_rows; r += r_step) {
      const size_t out_off = (size_t)(row_lo + r) * N + col_lo;
      __nv_bfloat16* const o_row = out_bf16 + out_off;
      const __nv_bfloat16* const sh_row = fold_sh ? (shared_bf16 + out_off) : nullptr;
      const float sh_wt = fold_sh ? __ldg(wts + (size_t)(row_lo + r) * slots + (slots - 1)) : 0.0f;
      for (int c0 = 0; c0 < tile_cols; c0 += 256) {
        const int col = c0 + lane8;
        if (col + 7 < tile_cols) {
          uint16_t* const sp = sc_u16 + (size_t)r * tile_cols + col;
#if TF_THOR_TC
          const uint4 raw = ld_l2_hint_u4(sp, pol_rd);
#else
          const uint4 raw = *reinterpret_cast<const uint4*>(sp);
#endif
          const uint32_t aw[4] = {raw.x, raw.y, raw.z, raw.w};
          float f[8];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float2 h2f = __half22float2(*reinterpret_cast<const __half2*>(&aw[k]));
            f[2 * k + 0] = h2f.x * inv_q_scale;
            f[2 * k + 1] = h2f.y * inv_q_scale;
          }
          if (fold_sh) {
#if TF_THOR_TC
            const uint4 sh_v = ld_l1na_l2_hint_u4(sh_row + col, pol_drop);
#else
            const uint4 sh_v = *reinterpret_cast<const uint4*>(sh_row + col);
#endif
            const uint32_t sw[4] = {sh_v.x, sh_v.y, sh_v.z, sh_v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float2 s2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&sw[k]));
              f[2 * k + 0] = __fmaf_rn(s2.x, sh_wt, f[2 * k + 0]);
              f[2 * k + 1] = __fmaf_rn(s2.y, sh_wt, f[2 * k + 1]);
            }
          }
#if TF_THOR_TC
          uint32_t bf0, bf1, bf2, bf3;
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf0) : "f"(f[0]), "f"(f[1]));
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf1) : "f"(f[2]), "f"(f[3]));
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf2) : "f"(f[4]), "f"(f[5]));
          asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(bf3) : "f"(f[6]), "f"(f[7]));
          if (l2hot_out)
            st_l2_hint_u4(o_row + col, bf0, bf1, bf2, bf3, pol_keep);
          else
            st_cs_u4(o_row + col, bf0, bf1, bf2, bf3);
          if (do_zero) st_l2_hint_v4_zero(sp, pol_keep);
          if (do_discard) {
            asm volatile("" :: "r"(bf0), "r"(bf1), "r"(bf2), "r"(bf3) : "memory");
            __syncwarp();
            if (!do_zero && (lane & 7) == 0) v17a_l2_discard_128(sp);
            if (fold_sh && (lane & 7) == 0) v17a_l2_discard_128(sh_row + col);
          }
#else
          (void)l2hot_out;
          if (do_zero) *reinterpret_cast<uint4*>(sp) = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
          for (int k = 0; k < 8; ++k) o_row[col + k] = __float2bfloat16_rn(f[k]);
#endif
        }
      }
    }
  }
}

}  // namespace tf_thor_w4a4

// V15-P1 exported 2-CTA Cluster TMA Multicast Epoch-Synchronized L2-Fit DN_SUM kernel (compiled into thor_experts.fatbin).
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1)
tf_thor_down_w4a4_sum_v15(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                          const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
                          const int* __restrict__ band_offs, const int* __restrict__ members,
                          const float* __restrict__ wts, int slots, float* __restrict__ out_sum, int M, int N,
                          int num_bands, const __grid_constant__ CUtensorMap tmx_fp4,
                          const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr, int tpu_override,
                          int cg_only, int band_only) {
  tf_thor_w4a4::body_down_w4a4_sum_v15_impl<true, false>(XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs,
                                                         members, wts, slots, out_sum, M, N, num_bands, &tmx_fp4,
                                                         &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only);
}

// V15.1 exported 2-CTA Cluster TMA Multicast B=1 BF16x2 REDG DN_SUM kernel (compiled into thor_experts.fatbin).
// Eliminates 85.4 GB y16 bounce at 32K with 1.0x W_down (B=1) and 133.5 MB BF16 out_sum (8x smaller than y16!).
extern "C" __global__ __cluster_dims__(2, 1, 1) void __launch_bounds__(tf_thor_w4a4::W4_DN13_THREADS, 1)
tf_thor_down_w4a4_sum_bf16_v151(const uint8_t* __restrict__ XSF, int sf_stride, const uint8_t* __restrict__ W_sfa,
                                const float* __restrict__ scale, int KG, int NB, const int* __restrict__ band_items,
                                const int* __restrict__ band_offs, const int* __restrict__ members,
                                const float* __restrict__ wts, int slots, __nv_bfloat16* __restrict__ out_sum, int M,
                                int N, int num_bands, const __grid_constant__ CUtensorMap tmx_fp4,
                                const __grid_constant__ CUtensorMap tmx_w_fp4, int* __restrict__ dyn_ctr,
                                int tpu_override, int cg_only, int band_only) {
  tf_thor_w4a4::body_down_w4a4_sum_v15_impl<true, true>(XSF, sf_stride, W_sfa, scale, KG, NB, band_items, band_offs,
                                                        members, wts, slots, out_sum, M, N, num_bands, &tmx_fp4,
                                                        &tmx_w_fp4, dyn_ctr, tpu_override, cg_only, band_only);
}
