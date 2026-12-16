// Thor (sm_110a) 16-row union-paged tcgen05 QSA prefill attention for G = 8, HD = 256 (Qwen4-35B-A3B).
// 16 consecutive rows x 8 query heads = 128 = exact full M=128 tcgen05.mma.cta_group::1 tile (zero wasted lanes,
// ~10-13x less KV DRAM traffic via 4-key block union + per-row bitmask, single-instruction N=256 MN-major PV,
// full 1M = 1,048,576-key context).
//
// v1.0 T4 Thor-20SM upgrades:
// - Dynamic-SMEM 1-warp/row union_d8 (131 KiB -> ~18 KiB at 32K -> 4 CTAs/SM) + compact 512-block IDs (idw < 0)
// - Lossless HK-major BF16 path (`TF_THOR_ATTN_FP8=off`): [HK, tok, HD] KV (29.2 MiB/head at 28.5K -> L2-fit),
//   .cs streaming, cp_wait2 3-in-flight pipeline, zero-tile/4-key skip, lazy softmax (thresh=6.0), LJF + 20-SM
//   Wave-Tail Split-K, fused fn_attn_gate_vec epilogue (skips s.ao & dead s.gxs_attn).
// - Default Hybrid FP8-QK + exact BF16-PV (`TF_THOR_ATTN_FP8=qk`, 21.9 MiB/head L2-fit, 516 TF FP8 QK + exact
//   BF16 PV, KS=4/VS=3, zero c_run/sV bug, optional pre-quantized Q_FP8 + fused gate epilogue).
// - Opt-in Per-Channel-V FP8 K+V (`TF_THOR_ATTN_FP8=all_pcv`, 14.6 MiB/head L2-fit, 516 TF FP8 QK & PV,
//   commutes exact per-channel sV[hk, d] to epilogue with fixed P_FP8_SCALE=16 & LAZY_M_THRESH=4.0, zero c_run bug).
// Included in place by thor_attn.cu (one fatbin image).
#pragma once

#include "common/rht4_epi.cuh"

#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL)
#define TF_TA_TC 1
#else
#define TF_TA_TC 0
#endif

namespace thor_attn_d8 {

constexpr int HD = 256;
constexpr int G = 8;
constexpr int GR = 16;             // 16 rows x 8 query heads = 128 = exact full M=128 tcgen05 tile
constexpr int BT = 64;             // 64 union keys per tile
constexpr int UMAX = 8208;         // 16 * 513, multiple of 16 blocks (64 keys)
constexpr int BW = 1028;           // uint32 mask words per row (>= UMAX / 8 = 1026, even for aligned uint2)
constexpr int T_UNION = 512;
constexpr int WPT = 16;
constexpr int MW = T_UNION * WPT;  // 8192 words = 262144 blocks = 1,048,576 keys (full 1M context)
constexpr int UNION_RB_W = 256;    // 256 uint32/warp = 1 KiB/warp = 16 KiB total (covers U <= 2048 in 1 pass!)
constexpr int UNION_SMEM = MW * 4 + MW * 4 + GR * UNION_RB_W * 4 + (T_UNION / 32) * 4;  // 82,048 B max (18.5 KiB @ 32K)
constexpr int KV4_B = 144;         // NVFP4 KV: 128B E2M1 codes + 16B E4M3 scales per head per token

struct Pg {
  const int* pt;
  long long ps;
  int ptok;
};

struct SplitSpec {
  float* po;       // [rem * split_s, 128, 256] FP32 unnormalized O slices
  float* pm;       // [rem * split_s, 128] FP32 m_run slices
  float* pl;       // [rem * split_s, 128] FP32 l_run slices
  int n_full;      // number of unsplit CTAs (blockIdx.x < n_full)
  int g_groups;    // groups per KV head (e.g., 128 for fused_rows=2048)
  int split_s;     // split factor S for tail tasks (2..5)
  int _pad;
};

// BF16 / KV4 forward kernel geometry (1 CTA/SM, 416 threads = 8 softmax [2 WGs] + 4 cp.async loader + 1 MMA warp)
constexpr int KS = 3;              // 3 K stages (96 KiB)
constexpr int VS = 2;              // 2 V stages (64 KiB)
constexpr int K_STG = BT * HD * 2;
constexpr int V_STG = BT * HD * 2;
constexpr int P_BUF = 128 * BT * 2;
constexpr int S_SM_MMAX_B = 2 * 2 * 128 * 4;       // 2,048 B: double-buffered s_mmax[2][2][128]
constexpr int S_SM_KMASK_B = 2 * 8 * 4;            // 64 B: double-buffered s_p_k_mask[2][8]
constexpr int S_SM_EXTRA = S_SM_MMAX_B + S_SM_KMASK_B;  // 2,112 B
constexpr int S_K = 0;
constexpr int S_V = S_K + KS * K_STG;
constexpr int S_P = S_V + VS * V_STG;
constexpr int S_BAR = S_P + 2 * P_BUF;
constexpr int NBAR = 19;
constexpr int S_EX_BF16 = (S_BAR + NBAR * 8 + 16 + 15) & ~15;  // 196,784 B (16B aligned)
constexpr int FWD_SMEM = S_EX_BF16 + S_SM_EXTRA;               // 198,896 B < 227 KiB
constexpr int RAW_CODES = 16 * 128;              // 2,048 B per loader warp (16 keys x 128 B E2M1 codes)
constexpr int RAW_SF = 16 * 16;                  // 256 B per loader warp (16 keys x 16 B E4M3 scales)
constexpr int RAW_WARP = RAW_CODES + RAW_SF;     // 2,304 B = 16 * 144 B
constexpr int RAW_STG = 4 * RAW_WARP;            // 9,216 B per raw NVFP4 staging buffer
constexpr int S_RAW = (FWD_SMEM + 127) & ~127;   // 198,912 B (128B aligned)
constexpr int S_OFF = S_RAW + 2 * RAW_STG;       // 217,344 B: 4 x 16 uint64 precomputed tile byte offsets (512 B)
constexpr int S_OK = S_OFF + 4 * 16 * 8;         // 217,856 B: 4 x 16 uint8 valid flags (64 B)
constexpr int FWD_KV4_SMEM = S_OK + 4 * 16;      // 217,920 B < 227 KiB
constexpr int FWD_THREADS = 416;
static_assert(FWD_KV4_SMEM + 1024 <= 227 * 1024, "one d8 tcgen05 kv4 attention CTA per SM");

// Hybrid FP8-QK + exact BF16-PV geometry (KS=4 FP8 K = 64 KiB, VS=3 BF16 V = 96 KiB, 2 BF16 P = 32 KiB)
constexpr int KS_QK = 4;
constexpr int VS_QK = 3;
constexpr int K_STG_FP8 = BT * HD;                         // 16,384 B (two 64x128 SW128 chunks)
constexpr int V_STG_FP8 = BT * HD;                         // 16,384 B (two 128x64 MN-major SW128 chunks)
constexpr int P_BUF_FP8 = 128 * BT;                        // 8,192 B (128x64 K-major SW64)
constexpr int SC_RING = 8;                                 // 8-slot ring (> KS_QK + 2 = 6 -> proven race-free)
constexpr int S_K_QK = 0;
constexpr int S_V_QK = S_K_QK + KS_QK * K_STG_FP8;         // 65,536 B (1024B aligned)
constexpr int S_P_QK = S_V_QK + VS_QK * V_STG;             // 163,840 B (1024B aligned)
constexpr int S_KS_QK = S_P_QK + 2 * P_BUF;                // 196,608 B: 8 x 64 fp32 K scales (2,048 B)
constexpr int S_BAR_QK = S_KS_QK + SC_RING * BT * 4;       // 198,656 B
constexpr int NBAR_QK = 1 + 2 * KS_QK + 2 * VS_QK + 8;     // 23 mbarriers
constexpr int S_EX_QK = (S_BAR_QK + NBAR_QK * 8 + 16 + 15) & ~15;  // 198,864 B
constexpr int FWD_QK_FP8_SMEM = S_EX_QK + S_SM_EXTRA;              // 200,976 B < 227 KiB
static_assert((S_V_QK & 1023) == 0 && (S_P_QK & 1023) == 0, "Hybrid QK-FP8 SMEM buffers must be 1024B aligned");
static_assert(FWD_QK_FP8_SMEM + 1024 <= 227 * 1024, "one d8 tcgen05 hybrid qk-fp8 CTA per SM");

// Per-Channel-V FP8 K+V geometry (KS=4 FP8 K = 64 KiB, VS=4 FP8 V = 64 KiB, 2 FP8 P = 16 KiB, V_SC[256] = 1 KiB)
constexpr int KS_FP8 = 4;
constexpr int VS_FP8 = 4;
constexpr int S_K_PCV = 0;
constexpr int S_V_PCV = S_K_PCV + KS_FP8 * K_STG_FP8;       // 65,536 B
constexpr int S_P_PCV = S_V_PCV + VS_FP8 * V_STG_FP8;       // 131,072 B (1024B aligned)
constexpr int S_KS_PCV = S_P_PCV + 2 * P_BUF_FP8;           // 147,456 B: 8 x 64 fp32 K scales (2,048 B)
constexpr int S_VSC_PCV = S_KS_PCV + SC_RING * BT * 4;      // 149,504 B: 256 fp32 per-channel V scales (1,024 B)
constexpr int S_BAR_PCV = S_VSC_PCV + HD * 4;               // 150,528 B
constexpr int NBAR_PCV = 1 + 2 * KS_FP8 + 2 * VS_FP8 + 8;   // 25 mbarriers
constexpr int S_EX_PCV = (S_BAR_PCV + NBAR_PCV * 8 + 16 + 15) & ~15;  // 150,752 B
constexpr int FWD_PCV_FP8_SMEM = S_EX_PCV + S_SM_EXTRA;               // 152,864 B < 227 KiB
static_assert((S_P_PCV & 1023) == 0, "PCV FP8 P buffer must be 1024B aligned for SWIZZLE_64B");
static_assert(FWD_PCV_FP8_SMEM + 1024 <= 227 * 1024, "one d8 tcgen05 pcv-fp8 CTA per SM");

// Hadamard-256 Per-Token V_FP8 + Hardware MXFP8 Block-32 P geometry (`TF_THOR_ATTN_FP8=mxf8_hv`, W15C 4-WG 672T):
// 672T = 16 softmax warps (4 WGs x 4 q-groups, 16 keys/WG, raw[16], <=96 regs, 43.8% occ) + 4 loader + 1 MMA.
// KS_M3=4 FP8 K (64 KiB) + VS_M3=4 FP8 V (64 KiB) + 2 FP8 P (16 KiB) + K_SC ring (2 KiB)
// + 64B bank-skew pad + V_SC ring (2 KiB) + 64B align pad + 2x SFA atoms (1 KiB) + 1x static SFB_ONES (0.5 KiB)
// + 2x s_ep packed-u32 staging (0.5 KiB) + 25 mbarriers + 4-WG extra (8,320 B) = 162,272 B (158.5 KiB << 227 KiB).
// SC_RING = 8 > KS_M3 + 2 = 6 -> mathematically race-free; +64B skew on S_VS_M3 gives 0 32-lane STS.32 bank conflicts.
constexpr int KS_M3 = 4;
constexpr int VS_M3 = 4;
constexpr int FWD_M3_THREADS = 672;
constexpr int SF_ATOM_B = 512;
constexpr int S_EP_M3_B = 2 * 64 * 4;                              // 512 B: double-buffered packed u32 e_p[2][64]
constexpr int S_SM_MMAX_4WG_B = 2 * 4 * 128 * 4;                   // 4,096 B: double-buffered s_mmax[2][4][128]
constexpr int S_SM_AMAX_4WG_B = 2 * 4 * 128 * 4;                   // 4,096 B: double-buffered s_amax[2][4][128]
constexpr int S_SM_KMASK_4WG_B = 2 * 16 * 4;                       // 128 B: double-buffered s_p_k_mask[2][16]
constexpr int S_SM_EXTRA_4WG = S_SM_MMAX_4WG_B + S_SM_AMAX_4WG_B + S_SM_KMASK_4WG_B;  // 8,320 B
constexpr int S_K_M3 = 0;
constexpr int S_V_M3 = S_K_M3 + KS_M3 * K_STG_FP8;                 // 65,536 B (1024B aligned)
constexpr int S_P_M3 = S_V_M3 + VS_M3 * V_STG_FP8;                 // 131,072 B (1024B aligned, >= 128 KiB epilogue)
constexpr int S_KS_M3 = S_P_M3 + 2 * P_BUF_FP8;                    // 147,456 B: 8 x 64 fp32 K_SC*(SCALE*LOG2E) (2,048 B)
constexpr int S_VS_M3 = S_KS_M3 + SC_RING * BT * 4 + 64;           // 149,568 B: +64B (16-bank) skew -> 0 STS.32 conflicts
constexpr int S_SFA_M3 = S_VS_M3 + SC_RING * BT * 4 + 64;          // 151,680 B: 2 x 512 B double-buffered SFA (128B aligned)
constexpr int S_SFB_M3 = S_SFA_M3 + 2 * SF_ATOM_B;                 // 152,704 B: 512 B static all-127u SFB (128B aligned)
constexpr int S_EP_M3 = S_SFB_M3 + SF_ATOM_B;                      // 153,216 B: 512 B packed u32 e_p staging (128B aligned)
constexpr int S_BAR_M3 = S_EP_M3 + S_EP_M3_B;                      // 153,728 B
constexpr int NBAR_M3 = 1 + 2 * KS_M3 + 2 * VS_M3 + 8;             // 25 mbarriers
constexpr int S_EX_M3 = (S_BAR_M3 + NBAR_M3 * 8 + 16 + 15) & ~15;  // 153,952 B
constexpr int FWD_MXF8_HV_SMEM = S_EX_M3 + S_SM_EXTRA_4WG;         // 162,272 B (158.5 KiB < 227 KiB)
static_assert((S_P_M3 & 1023) == 0 && S_P_M3 >= 131072, "MXF8-HV FP8 P buffer must be 1024B aligned and >= 128 KiB");
static_assert(((S_VS_M3 - S_KS_M3) & 127) == 64, "MXF8-HV V_SC must have 64B (16-bank) skew vs K_SC");
static_assert((S_SFA_M3 & 127) == 0 && (S_SFB_M3 & 127) == 0 && (S_EP_M3 & 127) == 0, "MXF8-HV SF atoms 128B aligned");
static_assert(SC_RING > KS_M3 + 2, "SC_RING must exceed KS_M3 + 2 to stay race-free");
static_assert(FWD_MXF8_HV_SMEM + 1024 <= 227 * 1024, "one d8 tcgen05 mxf8-hv CTA per SM");

// V15-P3a: 8-row union-paged GR=8 (64 queries/CTA) 2-CTA/SM tcgen05 geometry (`TF_THOR_V15_DSA_GR8=1`):
// - Union bloat drops ~2.39x -> ~1.55x at 30K context with 100% identical 2,048 top-k blocks per query.
// - 100% standard M=128 Layout D (full 516 TF): Q[0..63] duplicated in 32 KiB SMEM for Q@K^T -> single-buffered T_S,
//   and transposed PV (O_lo^T [128,64] += V_lo^T @ P^T, O_hi^T [128,64] += V_hi^T @ P^T, a_major=1, b_major=0).
// - SMEM = 114,160 B (111.5 KiB): 2 * (114,160 + 1,024) = 230,368 B <= 227 KiB -> guaranteed 2 CTAs/SM!
// - TMEM = 256 cols (204 used: O_lo 0..63, O_hi 64..127, S 128..191, SFA0 192..195, SFA1 196..199, SFB 200..203) -> 2 CTAs/SM!
// - 288 threads (4 softmax + 4 loader + 1 MMA), __launch_bounds__(288, 2) -> 576T/SM (<=112 regs/thread, 0 spills).
constexpr int GR8 = 8;
constexpr int UMAX_GR8 = 4112;                                      // >= 8 * 513 = 4104, multiple of 16 blocks (64 keys)
constexpr int BW_GR8 = 516;                                         // uint32 mask words/row (>= UMAX_GR8 / 8 = 514, even)
constexpr int T_UNION_GR8 = 256;                                    // 8 warps = 1 warp per row
constexpr int UNION_GR8_SMEM = MW * 4 + MW * 4 + GR8 * UNION_RB_W * 4 + (T_UNION_GR8 / 32) * 4;  // 73,760 B max (10.3 KiB @ 32K)
constexpr int KS_GR8 = 2;
constexpr int VS_GR8 = 2;
constexpr int FWD_GR8_THREADS = 288;
constexpr int Q_BUF_GR8 = 128 * HD;                                 // 32,768 B: two 128x128 SW128 chunks (Q[0..63] duplicated)
constexpr int P_BUF_GR8 = 64 * BT;                                  // 4,096 B: 64x64 K-major SW64
constexpr int S_K_GR8 = 0;                                          // 32,768 B (2 x 16 KiB)
constexpr int S_V_GR8 = S_K_GR8 + KS_GR8 * K_STG_FP8;              // 32,768 B (1024B aligned; +S_K = 64 KiB dead in epilogue)
constexpr int S_Q_GR8 = S_V_GR8 + VS_GR8 * V_STG_FP8;              // 65,536 B (1024B aligned)
constexpr int S_P_GR8 = S_Q_GR8 + Q_BUF_GR8;                       // 98,304 B (1024B aligned)
constexpr int S_KS_GR8 = S_P_GR8 + 2 * P_BUF_GR8;                  // 106,496 B: 8 x 64 fp32 K_SC*(SCALE*LOG2E) (2,048 B)
constexpr int S_VS_GR8 = S_KS_GR8 + SC_RING * BT * 4 + 64;         // 108,608 B: +64B bank-skew -> 0 STS.32 conflicts (2,048 B)
constexpr int S_SFA_GR8 = (S_VS_GR8 + SC_RING * BT * 4 + 127) & ~127;  // 110,720 B: 2 x 512 B SFA atoms (128B aligned)
constexpr int S_SFB_GR8 = S_SFA_GR8 + 2 * SF_ATOM_B;               // 111,744 B: 512 B static all-127u SFB atom (128B aligned)
constexpr int S_VMAX_GR8 = S_SFB_GR8 + SF_ATOM_B;                  // 112,256 B: 8 x 4 fp32 loader vmax4 (128 B)
constexpr int S_EV_GR8 = S_VMAX_GR8 + SC_RING * 4 * 4;             // 112,384 B: 8 x 2 u8 per-32-key-half UE8M0 e_sf (16 B)
constexpr int S_BAR_GR8 = S_EV_GR8 + SC_RING * 2;                  // 112,400 B (8B aligned)
constexpr int NBAR_GR8 = 1 + 2 * KS_GR8 + 2 * VS_GR8 + 2 + 4;      // 15 mbarriers: qr + 2*(kf,ke,vf,ve) + sf,se + 2*(pf,or)
constexpr int S_EX_GR8 = (S_BAR_GR8 + NBAR_GR8 * 8 + 16 + 15) & ~15;  // 112,544 B (16B aligned)
constexpr int S_GR8_MMAX_B = 2 * 128 * 4;                          // 1,024 B: double-buffered s_mmax[2][2][64]
constexpr int S_GR8_ALPHA_B = 2 * 64 * 4;                          // 512 B: double-buffered s_alpha[2][64]
constexpr int S_GR8_RM_B = 32;                                     // 32 B: s_rm[2][2] (16 B) + s_o_live (4 B) + pad
constexpr int S_GR8_KMASK_B = 48;                                  // 48 B: s_p_k_mask[2][4] (32 B) + pad
constexpr int FWD_MXF8_HV_GR8_SMEM = S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + S_GR8_RM_B + S_GR8_KMASK_B;  // 114,160 B
static_assert((S_V_GR8 & 1023) == 0 && (S_Q_GR8 & 1023) == 0 && (S_P_GR8 & 1023) == 0, "GR8 SMEM 1024B aligned");
static_assert(((S_VS_GR8 - S_KS_GR8) & 127) == 64, "GR8 V_SC must have 64B (16-bank) skew vs K_SC");
static_assert((S_SFA_GR8 & 127) == 0 && (S_SFB_GR8 & 127) == 0, "GR8 SF atoms must be 128B aligned");
static_assert(SC_RING > KS_GR8 + 2, "SC_RING must exceed KS_GR8 + 2 to stay race-free");
static_assert(2 * (FWD_MXF8_HV_GR8_SMEM + 1024) <= 227 * 1024, "two GR8 d8 tcgen05 attention CTAs must fit per SM");
constexpr uint32_t T_O_LO_GR8 = 0;
constexpr uint32_t T_O_HI_GR8 = 64;
constexpr uint32_t T_S_GR8 = 128;
constexpr uint32_t T_SFA0_GR8 = 192;
constexpr uint32_t T_SFA1_GR8 = 196;
constexpr uint32_t T_SFB_GR8 = 200;
static_assert(T_SFB_GR8 + 4 <= 256, "GR8 TMEM must fit in 256 cols for 2 CTAs/SM");

// TMEM allocation (512 cols exact; MXF8-HV uses 464 / 512 cols):
//   O[0..255] + S0[256..319] + S1[320..383] + Q[384..511 (BF16) or 384..447 (FP8)]
//   + SFA0[448..451] + SFA1[452..455] + SFB_ONES[456..463]
constexpr uint32_t T_O = 0;
constexpr uint32_t T_S0 = 256;
constexpr uint32_t T_S1 = 320;
constexpr uint32_t T_Q = 384;
constexpr uint32_t T_SFA0 = 448;
constexpr uint32_t T_SFA1 = 452;
constexpr uint32_t T_SFB_ONES = 456;

// Lazy online-softmax log2 thresholds:
// - BF16 PV (off / qk): 6.0 -> max P = 64.0 (100% exact normal range in BF16/FP32).
// - PCV FP8 PV (all_pcv): 4.0 -> max P = 16.0, multiplied by P_FP8_SCALE = 16.0 -> max 256.0 <= 448.0 E4M3 (zero c_run!).
// - V15-P3b Fast HV-FP8 (fast_pv / gr8): 3.5 -> max P = 11.31, multiplied by per-32-key-half normalized v_norm <= 32.0
//   -> max q_p = 362.0 <= 448.0 E4M3 (ZERO overflow, ZERO underflow; exact 2^(e_sf - 127) via hardware MXFP8 SFA!).
constexpr float LAZY_M_THRESH = 6.0f;
constexpr float LAZY_M_THRESH_PCV = 4.0f;
constexpr float LAZY_M_THRESH_FAST = 3.5f;
constexpr float P_FP8_SCALE = 16.0f;
constexpr float INV_P_FP8_SCALE = 0.0625f;

#if TF_TA_TC
__device__ __forceinline__ uint32_t su32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void bar_init(uint32_t b, uint32_t n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b) {
  asm volatile("{\n\t.reg .b64 st;\n\tmbarrier.arrive.shared::cta.b64 st, [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, uint32_t parity) {
  uint32_t ok;
  do {
    asm volatile(
        "{\n\t.reg .pred p;\n\tmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n\tselp.u32 %0, 1, 0, p;\n\t}\n"
        : "=r"(ok) : "r"(b), "r"(parity) : "memory");
  } while (!ok);
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z(uint32_t dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void sm_sync_wg() {
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
}
// Per-q 4-warp named barrier (warps {q, q+4, q+8, q+12}, all on SMSP q): eliminates cross-q straggler stalls!
__device__ __forceinline__ void bar_sync_q4(int q) {
  if (q == 0) {
    asm volatile("bar.sync 1, 128;\n" ::: "memory");
  } else if (q == 1) {
    asm volatile("bar.sync 2, 128;\n" ::: "memory");
  } else if (q == 2) {
    asm volatile("bar.sync 3, 128;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 4, 128;\n" ::: "memory");
  }
}
// Per-(pair, q) 2-warp named barrier (64 threads sharing a 32-key MXFP8 block, both on SMSP q): barriers 5..12.
__device__ __forceinline__ void bar_sync_pair2(int pair, int q) {
  const int id = pair * 4 + q;
  if (id == 0) {
    asm volatile("bar.sync 5, 64;\n" ::: "memory");
  } else if (id == 1) {
    asm volatile("bar.sync 6, 64;\n" ::: "memory");
  } else if (id == 2) {
    asm volatile("bar.sync 7, 64;\n" ::: "memory");
  } else if (id == 3) {
    asm volatile("bar.sync 8, 64;\n" ::: "memory");
  } else if (id == 4) {
    asm volatile("bar.sync 9, 64;\n" ::: "memory");
  } else if (id == 5) {
    asm volatile("bar.sync 10, 64;\n" ::: "memory");
  } else if (id == 6) {
    asm volatile("bar.sync 11, 64;\n" ::: "memory");
  } else {
    asm volatile("bar.sync 12, 64;\n" ::: "memory");
  }
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait1() { asm volatile("cp.async.wait_group 1;\n" ::: "memory"); }
__device__ __forceinline__ void cp_wait2() { asm volatile("cp.async.wait_group 2;\n" ::: "memory"); }
__device__ __forceinline__ void proxy_fence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void tc_before() { asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void tc_after() { asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory"); }
__device__ __forceinline__ void ld_wait() { asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void st_wait() { asm volatile("tcgen05.wait::st.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void tm_alloc(uint32_t dst, uint32_t cols) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(dst), "r"(cols) : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void tm_dealloc(uint32_t t, uint32_t cols) {
  asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(t), "r"(cols) : "memory");
}
__device__ __forceinline__ uint4 ld_cs_v4(const void* p) {
  uint4 v;
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
  return v;
}
__device__ __forceinline__ uint2 ld_cs_v2(const void* p) {
  uint2 v;
  asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n" : "=r"(v.x), "=r"(v.y) : "l"(p));
  return v;
}
__device__ __forceinline__ void st_cs_v4(void* p, uint4 v) {
  asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" ::"l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}
__device__ __forceinline__ void st_cs_v2(void* p, uint2 v) {
  asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" ::"l"(p), "r"(v.x), "r"(v.y) : "memory");
}
__device__ __forceinline__ uint64_t dup_f32x2(float x) {
  const uint32_t u = __float_as_uint(x);
  return static_cast<uint64_t>(u) | (static_cast<uint64_t>(u) << 32);
}
__device__ __forceinline__ uint64_t pack_f32x2(float a, float b) {
  return static_cast<uint64_t>(__float_as_uint(a)) | (static_cast<uint64_t>(__float_as_uint(b)) << 32);
}
__device__ __forceinline__ void mul_f32x2(uint32_t& a0, uint32_t& a1, uint64_t scale2) {
  uint64_t v = static_cast<uint64_t>(a0) | (static_cast<uint64_t>(a1) << 32);
  asm("mul.rn.f32x2 %0, %0, %1;" : "+l"(v) : "l"(scale2));
  a0 = static_cast<uint32_t>(v);
  a1 = static_cast<uint32_t>(v >> 32);
}
__device__ __forceinline__ uint64_t fma_f32x2(uint32_t a0, uint32_t a1, uint64_t b2, uint64_t c2) {
  const uint64_t a2 = static_cast<uint64_t>(a0) | (static_cast<uint64_t>(a1) << 32);
  uint64_t d2;
  asm("fma.rn.f32x2 %0, %1, %2, %3;" : "=l"(d2) : "l"(a2), "l"(b2), "l"(c2));
  return d2;
}
__device__ __forceinline__ void add_f32x2(uint64_t& acc2, float a, float b) {
  const uint64_t x2 = pack_f32x2(a, b);
  asm("add.rn.f32x2 %0, %0, %1;" : "+l"(acc2) : "l"(x2));
}
__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a & 0x7FFF7FFFu), "r"(b & 0x7FFF7FFFu));
  return r;
}
__device__ __forceinline__ uint16_t f2_to_e4m3x2(float lo, float hi) {
  uint16_t h;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(h) : "f"(lo), "f"(hi));
  return h;
}
__device__ __forceinline__ uint32_t f4_to_e4m3x4(float a, float b, float c, float d) {
  const uint16_t h0 = f2_to_e4m3x2(a, b);
  const uint16_t h1 = f2_to_e4m3x2(c, d);
  return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  const __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&b2);
}
// Bit-exact match to fn_attn_gate / fn_attn_gate_vec: bf16(o / (1 + exp(-g))).
__device__ __forceinline__ float rbf_gate_fast(float o, float g) {
  const float e = __expf(-g);
  const float s = __fdividef(o, __fadd_rn(1.0f, e));
  const int low = static_cast<int>(__float_as_uint(s) & 0xFFFFu);
  if (!(fabsf(g) <= 16.0f) || abs(low - 0x8000) <= 64 || (o != o) || (g != g))
    return tf_glue::rbf(__fdiv_rn(o, __fadd_rn(1.0f, tf_glue::tf_exp(-g))));
  return tf_glue::rbf(s);
}
__device__ __forceinline__ uint4 apply_gate_u4(uint4 o_u4, const __nv_bfloat16* gate_ptr) {
  const uint4 gv = ld_cs_v4(gate_ptr);
  const uint32_t ow[4] = {o_u4.x, o_u4.y, o_u4.z, o_u4.w};
  const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
  uint32_t rw[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float r0 = rbf_gate_fast(__uint_as_float(ow[j] << 16), __uint_as_float(gw[j] << 16));
    const float r1 = rbf_gate_fast(__uint_as_float(ow[j] & 0xFFFF0000u), __uint_as_float(gw[j] & 0xFFFF0000u));
    rw[j] = pack_bf2(r0, r1);
  }
  return make_uint4(rw[0], rw[1], rw[2], rw[3]);
}
__device__ __forceinline__ uint2 apply_gate_u2_val(uint2 o_u2, uint2 gv) {
  const float r0 = rbf_gate_fast(__uint_as_float(o_u2.x << 16), __uint_as_float(gv.x << 16));
  const float r1 = rbf_gate_fast(__uint_as_float(o_u2.x & 0xFFFF0000u), __uint_as_float(gv.x & 0xFFFF0000u));
  const float r2 = rbf_gate_fast(__uint_as_float(o_u2.y << 16), __uint_as_float(gv.y << 16));
  const float r3 = rbf_gate_fast(__uint_as_float(o_u2.y & 0xFFFF0000u), __uint_as_float(gv.y & 0xFFFF0000u));
  return make_uint2(pack_bf2(r0, r1), pack_bf2(r2, r3));
}
__device__ __forceinline__ uint2 apply_gate_u2(uint2 o_u2, const __nv_bfloat16* gate_ptr) {
  return apply_gate_u2_val(o_u2, ld_cs_v2(gate_ptr));
}
__device__ __forceinline__ void ld16(uint32_t t, uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, "
      "[%16];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15])
      : "r"(t) : "memory");
  ld_wait();
}
__device__ __forceinline__ void st16(uint32_t t, const uint32_t (&v)[16]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]) : "memory");
}
__device__ __forceinline__ void ld32_issue(uint32_t t, uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
      : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]), "=r"(v[8]),
        "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]), "=r"(v[16]),
        "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]), "=r"(v[24]),
        "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
      : "r"(t) : "memory");
}
__device__ __forceinline__ void ld32(uint32_t t, uint32_t (&v)[32]) {
  ld32_issue(t, v);
  ld_wait();
}
__device__ __forceinline__ void st32(uint32_t t, const uint32_t (&v)[32]) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
      "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32};\n" ::"r"(t),
      "r"(v[0]), "r"(v[1]), "r"(v[2]), "r"(v[3]), "r"(v[4]), "r"(v[5]), "r"(v[6]), "r"(v[7]), "r"(v[8]), "r"(v[9]),
      "r"(v[10]), "r"(v[11]), "r"(v[12]), "r"(v[13]), "r"(v[14]), "r"(v[15]), "r"(v[16]), "r"(v[17]), "r"(v[18]),
      "r"(v[19]), "r"(v[20]), "r"(v[21]), "r"(v[22]), "r"(v[23]), "r"(v[24]), "r"(v[25]), "r"(v[26]), "r"(v[27]),
      "r"(v[28]), "r"(v[29]), "r"(v[30]), "r"(v[31]) : "memory");
}
__device__ __forceinline__ void mma_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_f8_t(uint32_t d, uint32_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t}\n" ::"r"(d),
      "r"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void mma_f8_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %4, 0;\n\t@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}\n" ::"r"(d),
      "l"(a), "l"(b), "r"(idesc), "r"(acc) : "memory");
}
__device__ __forceinline__ void cp_sf_e(uint32_t tmem_col, uint64_t sdesc) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.cp.cta_group::1.32x128b.warpx4 [%0], %1;\n\t}\n" ::"r"(tmem_col),
      "l"(sdesc) : "memory");
}
__device__ __forceinline__ void mma_mxf8_s(uint32_t d, uint64_t a, uint64_t b, uint32_t idesc, uint32_t sfa,
                                           uint32_t sfb, uint32_t acc) {
  asm volatile(
      "{\n\t.reg .pred e, p;\n\telect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p, %6, 0;\n\t"
      "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X [%0], %1, %2, %3, [%4], [%5], p;\n\t}\n"
      ::"r"(d), "l"(a), "l"(b), "r"(idesc), "r"(sfa), "r"(sfb), "r"(acc) : "memory");
}
__device__ __forceinline__ void commit_e(uint32_t b) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}\n" ::"r"(b) : "memory");
}
__device__ constexpr uint32_t idesc_bf16(uint32_t n, uint32_t b_major = 0) {
  return (1u << 4) | (1u << 7) | (1u << 10) | (b_major << 16) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ constexpr uint32_t idesc_fp8(uint32_t n, uint32_t b_major = 0) {
  return (1u << 4) | (b_major << 16) | ((n >> 3) << 17) | ((128u >> 4) << 24);
}
__device__ constexpr uint32_t idesc_mxf8(uint32_t n, uint32_t sf_id, uint32_t b_major = 0, uint32_t a_major = 0) {
  return ((sf_id & 3u) << 4) | (a_major << 15) | (b_major << 16) | ((n >> 3) << 17) | (1u << 23) | ((128u >> 4) << 24) |
         ((sf_id & 3u) << 29);
}
__device__ __forceinline__ uint64_t sdesc_sf(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)(128u >> 4) << 16) | ((uint64_t)(128u >> 4) << 32) |
         (1ull << 46);
}
__device__ __forceinline__ uint64_t sdesc128_km(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(1024u >> 4) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ uint64_t sdesc64_km(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | (1ull << 16) | ((uint64_t)(512u >> 4) << 32) | (1ull << 46) | (4ull << 61);
}
__device__ __forceinline__ uint64_t sdesc128_mn(uint32_t addr, uint32_t lbo = 8192u, uint32_t sbo = 1024u) {
  return (uint64_t)((addr & 0x3FFFFu) >> 4) | ((uint64_t)((lbo >> 4) & 0x3FFFu) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3FFFu) << 32) | (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ float ex2_approx(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void kv4_unpack8_bf16_scaled(uint32_t qword, uint32_t sbf2, uint32_t& b0, uint32_t& b1,
                                                        uint32_t& b2, uint32_t& b3) {
  asm("{\n\t.reg .b8 q0, q1, q2, q3;\n\tmov.b32 {q0, q1, q2, q3}, %4;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %0, q0;\n\tcvt.rn.bf16x2.e2m1x2 %1, q1;\n\t"
      "cvt.rn.bf16x2.e2m1x2 %2, q2;\n\tcvt.rn.bf16x2.e2m1x2 %3, q3;\n\t}"
      : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(qword));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b0) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b1) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b2) : "r"(sbf2));
  asm("mul.rn.bf16x2 %0, %0, %1;" : "+r"(b3) : "r"(sbf2));
}
__device__ __forceinline__ void kv4_unpack8_bf16(uint32_t qword, uint8_t sf8, uint32_t& b0, uint32_t& b1,
                                                 uint32_t& b2, uint32_t& b3) {
  const uint16_t sh = static_cast<uint16_t>(sf8) | (static_cast<uint16_t>(sf8) << 8);
  uint32_t sbf2;
  asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(sbf2) : "h"(sh));
  kv4_unpack8_bf16_scaled(qword, sbf2, b0, b1, b2, b3);
}

template <bool PAGED>
__device__ __forceinline__ size_t kv4_tok_byte_off(int tok, int hk, int HK, const Pg& pg) {
  const size_t kstride = static_cast<size_t>(HK) * KV4_B;
  if constexpr (PAGED) {
    const unsigned ut = static_cast<unsigned>(tok);
    const int ptok = pg.ptok;
    const bool p2 = (ptok & (ptok - 1)) == 0;
    const int pg_id = p2 ? static_cast<int>(ut >> (__ffs(ptok) - 1)) : (tok / ptok);
    const int pg_in = p2 ? static_cast<int>(ut & static_cast<unsigned>(ptok - 1)) : (tok % ptok);
    return static_cast<size_t>(__ldg(pg.pt + pg_id)) * (static_cast<size_t>(pg.ps) * 2) +
           static_cast<size_t>(pg_in) * kstride + static_cast<size_t>(hk) * KV4_B;
  } else {
    return (static_cast<size_t>(tok) * HK + hk) * KV4_B;
  }
}

// Helper: rescale 64 FP32 columns of T_O in TMEM (quarter of HD=256 per 4-WG softmax warp) with ov[16] + FMUL2.
__device__ __forceinline__ void rescale_tmem_o_qtr(uint32_t tO_qtr, float o_scale) {
  const uint64_t sc2 = dup_f32x2(o_scale);
  for (int c = 0; c < 4; ++c) {
    uint32_t ov[16];
    ld16(tO_qtr + 16 * c, ov);
#pragma unroll
    for (int i = 0; i < 16; i += 2) mul_f32x2(ov[i], ov[i + 1], sc2);
    st16(tO_qtr + 16 * c, ov);
  }
  st_wait();
}

// Helper: 100%-coalesced (64B/4-lane, 0 excessive global sectors, 0 SMEM bank conflicts) quarter-Q load (64 dims -> 16 FP8
// TMEM cols per WG) reusing idle S_P_M3 (16 warps x 1,024 B = 16 KiB exact!). Returns per-head sQ (K_SC already carries
// SCALE * LOG2E from Producer).
__device__ __forceinline__ float load_q_fp8_to_tmem_qtr(unsigned char* sm_f, int warp, int wg, int q, int lane,
                                                        int m_row, uint32_t tQ_qtr, float* s_mmax_q,
                                                        const __nv_bfloat16* __restrict__ Q,
                                                        const unsigned char* __restrict__ Q_FP8,
                                                        const float* __restrict__ Q_SC, int r0, int r, int rows, int H,
                                                        int hk, int head_i, bool valid) {
  float sQ = 0.0f;
  const long long qh_idx = static_cast<long long>(r) * H + hk * G + head_i;
  uint32_t v[16];
  if (Q_FP8 != nullptr && Q_SC != nullptr) {
    if (valid) sQ = __ldg(Q_SC + qh_idx);
    uint4* const wsm = reinterpret_cast<uint4*>(sm_f + S_P_M3 + warp * 1024);
    const int col4 = lane & 3;
    const int sub_r = lane >> 2;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int rb = 0; rb < 2; ++rb) {
        const int rl = rb * 8 + sub_r;
        const int rm = 32 * q + half * 16 + rl;
        const int r_ld = r0 + (rm >> 3);
        uint4 w = make_uint4(0u, 0u, 0u, 0u);
        if (r_ld < rows) {
          const long long idx_ld = static_cast<long long>(r_ld) * H + hk * G + (rm & 7);
          w = ld_cs_v4(Q_FP8 + idx_ld * HD + wg * 64 + col4 * 16);
        }
        wsm[rl * 4 + (col4 ^ ((rl >> 1) & 3))] = w;
      }
      __syncwarp();
      if ((lane >> 4) == half) {
        const int rl = lane & 15;
        const int sw = (rl >> 1) & 3;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const uint4 w = wsm[rl * 4 + (c ^ sw)];
          v[4 * c + 0] = w.x;
          v[4 * c + 1] = w.y;
          v[4 * c + 2] = w.z;
          v[4 * c + 3] = w.w;
        }
      }
      __syncwarp();
    }
    st16(tQ_qtr, v);
  } else {
    const __nv_bfloat16* qp = valid ? (Q + qh_idx * HD + wg * 64) : nullptr;
    float am_qtr = 0.0f;
    if (valid) {
      uint32_t m_bf2 = 0u;
#pragma unroll
      for (int g8 = 0; g8 < 8; ++g8) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(qp + g8 * 8));
        const uint32_t m01 = bf16x2_absmax(w.x, w.y);
        const uint32_t m23 = bf16x2_absmax(w.z, w.w);
        m_bf2 = bf16x2_absmax(m_bf2, bf16x2_absmax(m01, m23));
      }
      am_qtr = fmaxf(__uint_as_float(m_bf2 << 16), __uint_as_float(m_bf2 & 0xFFFF0000u));
    }
    s_mmax_q[wg * 128 + m_row] = am_qtr;
    bar_sync_q4(q);
    const float am_01 = fmaxf(s_mmax_q[m_row], s_mmax_q[128 + m_row]);
    const float am_23 = fmaxf(s_mmax_q[256 + m_row], s_mmax_q[384 + m_row]);
    const float am_q = fmaxf(am_01, am_23);
    const bool nz_q = (am_q > 1e-30f);
    sQ = nz_q ? __fmul_rn(am_q, 1.0f / 448.0f) : 0.0f;
    const float inv_sq = nz_q ? __fdiv_rn(448.0f, am_q) : 0.0f;
    if (valid && inv_sq != 0.0f) {
#pragma unroll
      for (int g8 = 0; g8 < 8; ++g8) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(qp + g8 * 8));
        const float f0 = __fmul_rn(__uint_as_float(w.x << 16), inv_sq);
        const float f1 = __fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), inv_sq);
        const float f2 = __fmul_rn(__uint_as_float(w.y << 16), inv_sq);
        const float f3 = __fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), inv_sq);
        const float f4 = __fmul_rn(__uint_as_float(w.z << 16), inv_sq);
        const float f5 = __fmul_rn(__uint_as_float(w.z & 0xFFFF0000u), inv_sq);
        const float f6 = __fmul_rn(__uint_as_float(w.w << 16), inv_sq);
        const float f7 = __fmul_rn(__uint_as_float(w.w & 0xFFFF0000u), inv_sq);
        v[2 * g8 + 0] = f4_to_e4m3x4(f0, f1, f2, f3);
        v[2 * g8 + 1] = f4_to_e4m3x4(f4, f5, f6, f7);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 16; ++i) v[i] = 0u;
    }
    st16(tQ_qtr, v);
  }
  st_wait();
  return sQ;
}

// Helper: rescale 128 FP32 columns of T_O in TMEM (half of HD=256 per softmax WG) with single-buffered ov[32] + FMUL2.
__device__ __forceinline__ void rescale_tmem_o_half(uint32_t tO_half, float o_scale) {
  const uint64_t sc2 = dup_f32x2(o_scale);
  for (int c = 0; c < 4; ++c) {
    uint32_t ov[32];
    ld32(tO_half + 32 * c, ov);
#pragma unroll
    for (int i = 0; i < 32; i += 2) mul_f32x2(ov[i], ov[i + 1], sc2);
    st32(tO_half + 32 * c, ov);
  }
  st_wait();
}

// Helper: load half of Q (128 dims per WG -> 32 FP8 TMEM cols) either from pre-quantized Q_FP8/Q_SC or on-the-fly BF16.
__device__ __forceinline__ float load_q_fp8_to_tmem_half(uint32_t tQ_half, int wg, int m_row, float* s_mmax_q,
                                                         const __nv_bfloat16* __restrict__ Q,
                                                         const unsigned char* __restrict__ Q_FP8,
                                                         const float* __restrict__ Q_SC, int r, int H, int hk,
                                                         int head_i, bool valid, float SCALE) {
  float sQ = 0.0f;
  const long long qh_idx = static_cast<long long>(r) * H + hk * G + head_i;
  if (Q_FP8 != nullptr && Q_SC != nullptr) {
    if (valid) sQ = __ldg(Q_SC + qh_idx);
    const unsigned char* qfp = valid ? (Q_FP8 + qh_idx * HD + wg * 128) : nullptr;
    uint32_t v[32];
    if (valid) {
#pragma unroll
      for (int g4 = 0; g4 < 8; ++g4) {
        const uint4 w = ld_cs_v4(qfp + g4 * 16);
        v[4 * g4 + 0] = w.x;
        v[4 * g4 + 1] = w.y;
        v[4 * g4 + 2] = w.z;
        v[4 * g4 + 3] = w.w;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) v[i] = 0u;
    }
    st32(tQ_half, v);
  } else {
    const __nv_bfloat16* qp = valid ? (Q + qh_idx * HD + wg * 128) : nullptr;
    float am_half = 0.0f;
    if (valid) {
      uint32_t m_bf2 = 0u;
#pragma unroll
      for (int g8 = 0; g8 < 16; ++g8) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(qp + g8 * 8));
        const uint32_t m01 = bf16x2_absmax(w.x, w.y);
        const uint32_t m23 = bf16x2_absmax(w.z, w.w);
        m_bf2 = bf16x2_absmax(m_bf2, bf16x2_absmax(m01, m23));
      }
      am_half = fmaxf(__uint_as_float(m_bf2 << 16), __uint_as_float(m_bf2 & 0xFFFF0000u));
    }
    s_mmax_q[wg * 128 + m_row] = am_half;
    sm_sync_wg();
    const float am_q = fmaxf(s_mmax_q[m_row], s_mmax_q[128 + m_row]);
    const bool nz_q = (am_q > 1e-30f);
    sQ = nz_q ? __fmul_rn(am_q, 1.0f / 448.0f) : 0.0f;
    const float inv_sq = nz_q ? __fdiv_rn(448.0f, am_q) : 0.0f;
    uint32_t v[32];
    if (valid && inv_sq != 0.0f) {
#pragma unroll
      for (int g8 = 0; g8 < 16; ++g8) {
        const uint4 w = __ldg(reinterpret_cast<const uint4*>(qp + g8 * 8));
        const float f0 = __fmul_rn(__uint_as_float(w.x << 16), inv_sq);
        const float f1 = __fmul_rn(__uint_as_float(w.x & 0xFFFF0000u), inv_sq);
        const float f2 = __fmul_rn(__uint_as_float(w.y << 16), inv_sq);
        const float f3 = __fmul_rn(__uint_as_float(w.y & 0xFFFF0000u), inv_sq);
        const float f4 = __fmul_rn(__uint_as_float(w.z << 16), inv_sq);
        const float f5 = __fmul_rn(__uint_as_float(w.z & 0xFFFF0000u), inv_sq);
        const float f6 = __fmul_rn(__uint_as_float(w.w << 16), inv_sq);
        const float f7 = __fmul_rn(__uint_as_float(w.w & 0xFFFF0000u), inv_sq);
        v[2 * g8 + 0] = f4_to_e4m3x4(f0, f1, f2, f3);
        v[2 * g8 + 1] = f4_to_e4m3x4(f4, f5, f6, f7);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 32; ++i) v[i] = 0u;
    }
    st32(tQ_half, v);
  }
  st_wait();
  return __fmul_rn(sQ, __fmul_rn(SCALE, 1.4426950408889634f));
}

// Helper: 100%-coalesced (32/32 B) SMEM-staged BF16 epilogue + optional fused gate for 128 dims (1 WG half).
// Reuses dead S_K SMEM (warp * 4096 B, 8 warps = 32 KiB << 64 KiB) with 0 bank conflicts via (g4 ^ ((rl>>1)&3)) swizzle.
template <bool PCV_SCALE>
__device__ __forceinline__ void epilogue_bf16_coalesced(unsigned char* sm_f, int warp, int wg, int q, int lane,
                                                        uint32_t tO_half, float l_run, float out_scale,
                                                        const float* s_vsc, __nv_bfloat16* OUT, int r0, int rows,
                                                        int H, int hk, const __nv_bfloat16* GATE_P, int gate_pw) {
  uint4* const wsm = reinterpret_cast<uint4*>(sm_f + warp * 4096);
  const float inv_l = (l_run > 0.0f) ? __fdiv_rn(out_scale, l_run) : 0.0f;
  const uint64_t inv2 = dup_f32x2(inv_l);
  const bool any_nz = __any_sync(0xffffffffu, l_run > 0.0f);
  const int sw_w = (lane >> 1) & 3;
  const int g4_r = lane & 3;
  const int r_sub = lane >> 2;
  for (int c = 0; c < 4; ++c) {
    if (any_nz) {
      uint32_t ov[32];
      ld32(tO_half + 32 * c, ov);
      if (l_run > 0.0f) {
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) {
          uint32_t w[4];
          const int base_d = wg * 128 + 32 * c + 8 * g4;
#pragma unroll
          for (int p = 0; p < 4; ++p) {
            const int idx = 8 * g4 + 2 * p;
            if constexpr (PCV_SCALE) {
              const float f0 = __fmul_rn(__uint_as_float(ov[idx]), __fmul_rn(inv_l, s_vsc[base_d + 2 * p]));
              const float f1 = __fmul_rn(__uint_as_float(ov[idx + 1]), __fmul_rn(inv_l, s_vsc[base_d + 2 * p + 1]));
              w[p] = pack_bf2(f0, f1);
            } else {
              mul_f32x2(ov[idx], ov[idx + 1], inv2);
              w[p] = pack_bf2(__uint_as_float(ov[idx]), __uint_as_float(ov[idx + 1]));
            }
          }
          wsm[lane * 4 + (g4 ^ sw_w)] = make_uint4(w[0], w[1], w[2], w[3]);
        }
      } else {
#pragma unroll
        for (int g4 = 0; g4 < 4; ++g4) wsm[lane * 4 + (g4 ^ sw_w)] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
#pragma unroll
      for (int g4 = 0; g4 < 4; ++g4) wsm[lane * 4 + (g4 ^ sw_w)] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
#pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
      const int rl = rb * 8 + r_sub;
      const int rm = 32 * q + rl;
      const int r = r0 + (rm >> 3);
      if (r < rows) {
        const int h_idx = hk * G + (rm & 7);
        const int d_off = wg * 128 + 32 * c + 8 * g4_r;
        uint4 out_u4 = wsm[rl * 4 + (g4_r ^ ((rl >> 1) & 3))];
        if (GATE_P != nullptr) {
          const __nv_bfloat16* gp = GATE_P + static_cast<long long>(r) * gate_pw + h_idx * 2 * HD + HD + d_off;
          out_u4 = apply_gate_u4(out_u4, gp);
        }
        st_cs_v4(OUT + (static_cast<long long>(r) * H + h_idx) * HD + d_off, out_u4);
      }
    }
    __syncwarp();
  }
}

// Helper: 100%-coalesced (32/32 B) SMEM-staged FP32 split-K epilogue for 128 dims (1 WG half).
template <bool PCV_SCALE>
__device__ __forceinline__ void epilogue_split_coalesced(unsigned char* sm_f, int warp, int wg, int q, int lane,
                                                         uint32_t tO_half, float m_run, float l_run,
                                                         const float* s_vsc, const SplitSpec& sp, int slice_idx) {
  uint4* const wsm = reinterpret_cast<uint4*>(sm_f + warp * 4096);
  const bool any_nz = __any_sync(0xffffffffu, l_run > 0.0f);
  const int sw_w = lane & 7;
  const int g4_r = lane & 7;
  const int r_sub = lane >> 3;
  for (int c = 0; c < 4; ++c) {
    if (any_nz) {
      uint32_t ov[32];
      ld32(tO_half + 32 * c, ov);
      if (l_run > 0.0f) {
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) {
          if constexpr (PCV_SCALE) {
            const int d0 = wg * 128 + 32 * c + 4 * g4;
            const float f0 = __fmul_rn(__uint_as_float(ov[4 * g4 + 0]), __fmul_rn(INV_P_FP8_SCALE, s_vsc[d0 + 0]));
            const float f1 = __fmul_rn(__uint_as_float(ov[4 * g4 + 1]), __fmul_rn(INV_P_FP8_SCALE, s_vsc[d0 + 1]));
            const float f2 = __fmul_rn(__uint_as_float(ov[4 * g4 + 2]), __fmul_rn(INV_P_FP8_SCALE, s_vsc[d0 + 2]));
            const float f3 = __fmul_rn(__uint_as_float(ov[4 * g4 + 3]), __fmul_rn(INV_P_FP8_SCALE, s_vsc[d0 + 3]));
            wsm[lane * 8 + (g4 ^ sw_w)] =
                make_uint4(__float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3));
          } else {
            wsm[lane * 8 + (g4 ^ sw_w)] =
                make_uint4(ov[4 * g4 + 0], ov[4 * g4 + 1], ov[4 * g4 + 2], ov[4 * g4 + 3]);
          }
        }
      } else {
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) wsm[lane * 8 + (g4 ^ sw_w)] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
#pragma unroll
      for (int g4 = 0; g4 < 8; ++g4) wsm[lane * 8 + (g4 ^ sw_w)] = make_uint4(0u, 0u, 0u, 0u);
    }
    __syncwarp();
#pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      const int rl = rb * 4 + r_sub;
      const int rm = 32 * q + rl;
      const int d_off = wg * 128 + 32 * c + 4 * g4_r;
      st_cs_v4(sp.po + (static_cast<size_t>(slice_idx) * 128 + rm) * HD + d_off, wsm[rl * 8 + (g4_r ^ (rl & 7))]);
    }
    __syncwarp();
  }
  if (wg == 0) {
    const int m_row = 32 * q + lane;
    sp.pm[static_cast<size_t>(slice_idx) * 128 + m_row] = m_run;
    sp.pl[static_cast<size_t>(slice_idx) * 128 + m_row] = l_run;
  }
}

// In-place 32-point in-register FWHT (bits 0..4) operating directly on 32 uint32-aliased FP32 registers (0 extra regs).
__device__ __forceinline__ void fwht32_reg_u32(uint32_t (&ov)[32]) {
#pragma unroll
  for (int st = 1; st <= 16; st <<= 1) {
#pragma unroll
    for (int i = 0; i < 32; i += (st << 1)) {
#pragma unroll
      for (int j = 0; j < st; ++j) {
        const float va = __uint_as_float(ov[i + j]);
        const float vb = __uint_as_float(ov[i + j + st]);
        ov[i + j] = __float_as_uint(__fadd_rn(va, vb));
        ov[i + j + st] = __float_as_uint(__fsub_rn(va, vb));
      }
    }
  }
}

// In-place 8-point in-register FWHT (bits 5..7 across the 8 32-col chunks).
__device__ __forceinline__ void fwht8_reg(float (&x)[8]) {
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = __fadd_rn(x[i], x[i + 1]);
    const float b = __fsub_rn(x[i], x[i + 1]);
    x[i] = a;
    x[i + 1] = b;
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = __fadd_rn(x[i + j], x[i + j + 2]);
      const float b = __fsub_rn(x[i + j], x[i + j + 2]);
      x[i + j] = a;
      x[i + j + 2] = b;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = __fadd_rn(x[j], x[j + 4]);
    const float b = __fsub_rn(x[j], x[j + 4]);
    x[j] = a;
    x[j + 4] = b;
  }
}

// Coalesced BF16 or direct Block-32 MXFP8 epilogue + exact inverse Hadamard-256 (H_256^T = 1/16 * W_8 \otimes W_32)
// + optional fused gate for 4-WG (16 softmax warps: wg in 0..3, 64 O-cols/WG, 2 rb rows/WG, per-q bar_sync_q4).
// Reuses dead S_K + S_V SMEM (128 KiB = 4 q-groups x 32 KiB, 0 bank conflicts via g4 ^ (rl & 7)).
// Hoists GATE_P prefetch (rolling 4-ahead gbuf[4]) ahead of LDS + fwht8_reg and compresses x0..x3 -> uint2 b_all[8]
// (-16 regs before rbf_gate_fast/MXFP8 emit -> <=72 regs, 0 B spills at 672T).
template <bool EPIQ_MXF8 = false>
__device__ __forceinline__ void epilogue_hv_coalesced(unsigned char* sm_f, int wg, int q, int lane,
                                                      uint32_t tO_qtr, float l_run, __nv_bfloat16* OUT,
                                                      uint8_t* X_Q, uint8_t* X_SF, int row_off, int r0,
                                                      int rows, int H, int hk, const __nv_bfloat16* GATE_P,
                                                      int gate_pw) {
  uint4* const wsm_q = reinterpret_cast<uint4*>(sm_f + q * 32768);
  const float inv_l = (l_run > 0.0f) ? __fdiv_rn(0.0625f, l_run) : 0.0f;
  const uint64_t inv2 = dup_f32x2(inv_l);
  const bool any_nz = __any_sync(0xffffffffu, l_run > 0.0f);
  const int sw_w = lane & 7;
  // Phase 1: TMEM ld32 (2 chunks of 32 cols per WG) -> scale by 1/(16*l_run) -> in-register W_32 -> bank-conflict-free STS.128.
  for (int c = 0; c < 2; ++c) {
    const int ch = wg * 2 + c;
    uint4* const ch_dst = wsm_q + (ch * 32 + lane) * 8;
    if (any_nz) {
      uint32_t ov[32];
      ld32(tO_qtr + 32 * c, ov);
      if (l_run > 0.0f) {
#pragma unroll
        for (int i = 0; i < 32; i += 2) mul_f32x2(ov[i], ov[i + 1], inv2);
        fwht32_reg_u32(ov);
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) {
          ch_dst[g4 ^ sw_w] = make_uint4(ov[4 * g4 + 0], ov[4 * g4 + 1], ov[4 * g4 + 2], ov[4 * g4 + 3]);
        }
      } else {
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) ch_dst[g4 ^ sw_w] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
#pragma unroll
      for (int g4 = 0; g4 < 8; ++g4) ch_dst[g4 ^ sw_w] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  bar_sync_q4(q);
  // Phase 2: 1 token row r = r0 + 4*q + wg per warp (100% warp-uniform), 2 rb iterations (8 heads).
  const int g4_r = lane & 7;
  const int r_sub = lane >> 3;
  const int r = r0 + 4 * q + wg;
  if (r < rows) {
    const int h_base = hk * G;
#pragma unroll 1
    for (int rb = 0; rb < 2; ++rb) {
      const int rl = wg * 8 + rb * 4 + r_sub;
      const int h_idx = h_base + rb * 4 + r_sub;
      const __nv_bfloat16* const gate_row =
          (GATE_P != nullptr) ? (GATE_P + static_cast<long long>(r) * gate_pw + h_idx * 2 * HD + HD) : nullptr;
      uint2 gbuf[4] = {};
      if (gate_row != nullptr) {
#pragma unroll
        for (int c = 0; c < 4; ++c) gbuf[c] = ld_cs_v2(gate_row + c * 32 + g4_r * 4);
      }
      float x0[8], x1[8], x2[8], x3[8];
      const int sw_r = g4_r ^ (rl & 7);
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) {
        const uint4 v = wsm_q[(ch * 32 + rl) * 8 + sw_r];
        x0[ch] = __uint_as_float(v.x);
        x1[ch] = __uint_as_float(v.y);
        x2[ch] = __uint_as_float(v.z);
        x3[ch] = __uint_as_float(v.w);
      }
      fwht8_reg(x0);
      fwht8_reg(x1);
      fwht8_reg(x2);
      fwht8_reg(x3);
      uint2 b_all[8];
#pragma unroll
      for (int ch = 0; ch < 8; ++ch) {
        b_all[ch] = make_uint2(pack_bf2(x0[ch], x1[ch]), pack_bf2(x2[ch], x3[ch]));
      }
      if constexpr (EPIQ_MXF8) {
        const int K = H * HD;
        const int cp = ((K >> 5) + 3) & ~3;
        const long long rg = static_cast<long long>(row_off) + r;
        uint32_t sf0 = 0u, sf1 = 0u;
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
          uint2 out_u2 = b_all[ch];
          if (gate_row != nullptr) {
            const uint2 gv = gbuf[ch & 3];
            if (ch < 4) gbuf[ch] = ld_cs_v2(gate_row + (ch + 4) * 32 + g4_r * 4);
            out_u2 = apply_gate_u2_val(out_u2, gv);
          }
          const float f0 = __uint_as_float(out_u2.x << 16);
          const float f1 = __uint_as_float(out_u2.x & 0xFFFF0000u);
          const float f2 = __uint_as_float(out_u2.y << 16);
          const float f3 = __uint_as_float(out_u2.y & 0xFFFF0000u);
          const uint32_t e = rht4_epi::quant_block32_mxfp8_8lane_emit(
              f0, f1, f2, f3, rg, h_idx * 8 + ch, g4_r, X_Q, X_SF, K, cp, true, false);
          if (ch < 4) {
            sf0 |= (e & 0xFFu) << (8 * ch);
          } else {
            sf1 |= (e & 0xFFu) << (8 * (ch - 4));
          }
        }
        if (g4_r == 0) {
          *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + 0, cp)) = sf0;
          *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + 4, cp)) = sf1;
        }
      } else {
        __nv_bfloat16* const out_row = OUT + (static_cast<long long>(r) * H + h_idx) * HD;
#pragma unroll
        for (int ch = 0; ch < 8; ++ch) {
          const int d_off = ch * 32 + g4_r * 4;
          uint2 out_u2 = b_all[ch];
          if (gate_row != nullptr) {
            const uint2 gv = gbuf[ch & 3];
            if (ch < 4) gbuf[ch] = ld_cs_v2(gate_row + (ch + 4) * 32 + g4_r * 4);
            out_u2 = apply_gate_u2_val(out_u2, gv);
          }
          st_cs_v2(out_row + d_off, out_u2);
        }
      }
    }
  }
}

// Coalesced FP32 Split-K epilogue + exact inverse Hadamard-256 for 4-WG (H_256^T applied BEFORE sp.po store).
__device__ __forceinline__ void epilogue_split_coalesced_hv(unsigned char* sm_f, int wg, int q, int lane,
                                                            uint32_t tO_qtr, float m_run, float l_run,
                                                            const SplitSpec& sp, int slice_idx) {
  uint4* const wsm_q = reinterpret_cast<uint4*>(sm_f + q * 32768);
  const uint64_t sc2 = dup_f32x2(0.0625f);
  const bool any_nz = __any_sync(0xffffffffu, l_run > 0.0f);
  const int sw_w = lane & 7;
  for (int c = 0; c < 2; ++c) {
    const int ch = wg * 2 + c;
    uint4* const ch_dst = wsm_q + (ch * 32 + lane) * 8;
    if (any_nz) {
      uint32_t ov[32];
      ld32(tO_qtr + 32 * c, ov);
      if (l_run > 0.0f) {
#pragma unroll
        for (int i = 0; i < 32; i += 2) mul_f32x2(ov[i], ov[i + 1], sc2);
        fwht32_reg_u32(ov);
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) {
          ch_dst[g4 ^ sw_w] = make_uint4(ov[4 * g4 + 0], ov[4 * g4 + 1], ov[4 * g4 + 2], ov[4 * g4 + 3]);
        }
      } else {
#pragma unroll
        for (int g4 = 0; g4 < 8; ++g4) ch_dst[g4 ^ sw_w] = make_uint4(0u, 0u, 0u, 0u);
      }
    } else {
#pragma unroll
      for (int g4 = 0; g4 < 8; ++g4) ch_dst[g4 ^ sw_w] = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  bar_sync_q4(q);
  const int g4_r = lane & 7;
  const int r_sub = lane >> 3;
#pragma unroll 1
  for (int rb = 0; rb < 2; ++rb) {
    const int rl = wg * 8 + rb * 4 + r_sub;
    const int rm = 32 * q + rl;
    float x0[8], x1[8], x2[8], x3[8];
    const int sw_r = g4_r ^ (rl & 7);
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      const uint4 v = wsm_q[(ch * 32 + rl) * 8 + sw_r];
      x0[ch] = __uint_as_float(v.x);
      x1[ch] = __uint_as_float(v.y);
      x2[ch] = __uint_as_float(v.z);
      x3[ch] = __uint_as_float(v.w);
    }
    fwht8_reg(x0);
    fwht8_reg(x1);
    fwht8_reg(x2);
    fwht8_reg(x3);
    float* const po_row = sp.po + (static_cast<size_t>(slice_idx) * 128 + rm) * HD;
#pragma unroll
    for (int ch = 0; ch < 8; ++ch) {
      const int d_off = ch * 32 + g4_r * 4;
      st_cs_v4(po_row + d_off, make_uint4(__float_as_uint(x0[ch]), __float_as_uint(x1[ch]),
                                          __float_as_uint(x2[ch]), __float_as_uint(x3[ch])));
    }
  }
  if (wg == 0) {
    const int m_row = 32 * q + lane;
    sp.pm[static_cast<size_t>(slice_idx) * 128 + m_row] = m_run;
    sp.pl[static_cast<size_t>(slice_idx) * 128 + m_row] = l_run;
  }
}

// Legacy coalesced NVFP4 -> [tok, HK, HD] BF16 dequantizer.
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_range_impl(const unsigned char* __restrict__ KC,
                                                       const unsigned char* __restrict__ VC,
                                                       __nv_bfloat16* __restrict__ K_OUT,
                                                       __nv_bfloat16* __restrict__ V_OUT, int t0, int HK, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok = t0 + static_cast<int>(blockIdx.x);
  const int hk = static_cast<int>(blockIdx.y);
  const size_t off = kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const unsigned char* src = (warp == 0 ? KC : VC) + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  __nv_bfloat16* dst = (warp == 0 ? K_OUT : V_OUT) + (static_cast<size_t>(tok) * HK + hk) * HD + lane * 8;
  *reinterpret_cast<uint4*>(dst) = make_uint4(b0, b1, b2, b3);
}

// Coalesced NVFP4 -> HK-major [HK, tok_stride, HD] BF16 K + BF16 V dequantizer (mode `off`).
// Grid: ((count + 3) / 4, HK), Block: 256 (8 warps = 4 tokens x {K, V} per CTA).
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_hk_impl(const unsigned char* __restrict__ KC,
                                                    const unsigned char* __restrict__ VC,
                                                    __nv_bfloat16* __restrict__ K_OUT,
                                                    __nv_bfloat16* __restrict__ V_OUT, int t0, int count, int HK,
                                                    int tok_stride, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x) * 4 + (warp >> 1);
  if (idx >= count) return;
  const int is_v = warp & 1;
  const int tok = t0 + idx;
  const int hk = static_cast<int>(blockIdx.y);
  const size_t off = kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const unsigned char* src = (is_v == 0 ? KC : VC) + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  __nv_bfloat16* dst = (is_v == 0 ? K_OUT : V_OUT) + (static_cast<size_t>(hk) * tok_stride + tok) * HD + lane * 8;
  *reinterpret_cast<uint4*>(dst) = make_uint4(b0, b1, b2, b3);
}

// Coalesced NVFP4 -> HK-major Hybrid: FP8 E4M3 K + FP32 K_SC + exact BF16 V (mode `qk`, DEFAULT).
// Grid: ((count + 3) / 4, HK), Block: 256 (8 warps = 4 tokens x {K_FP8, V_BF16} per CTA).
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_qk_fp8_impl(const unsigned char* __restrict__ KC,
                                                        const unsigned char* __restrict__ VC,
                                                        unsigned char* __restrict__ K_FP8,
                                                        float* __restrict__ K_SC,
                                                        __nv_bfloat16* __restrict__ V_BF16, int t0, int count, int HK,
                                                        int tok_stride, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x) * 4 + (warp >> 1);
  if (idx >= count) return;
  const int is_v = warp & 1;
  const int tok = t0 + idx;
  const int hk = static_cast<int>(blockIdx.y);
  const size_t off = kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const unsigned char* src = (is_v == 0 ? KC : VC) + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  const size_t flat_tok = static_cast<size_t>(hk) * tok_stride + tok;
  if (is_v) {
    *reinterpret_cast<uint4*>(V_BF16 + flat_tok * HD + lane * 8) = make_uint4(b0, b1, b2, b3);
    return;
  }
  const uint32_t m01 = bf16x2_absmax(b0, b1);
  const uint32_t m23 = bf16x2_absmax(b2, b3);
  const uint32_t m = bf16x2_absmax(m01, m23);
  float am = fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const bool nz = (am > 1e-30f);
  const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
  const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
  const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b0 << 16), inv),
                                   __fmul_rn(__uint_as_float(b0 & 0xFFFF0000u), inv),
                                   __fmul_rn(__uint_as_float(b1 << 16), inv),
                                   __fmul_rn(__uint_as_float(b1 & 0xFFFF0000u), inv));
  const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b2 << 16), inv),
                                   __fmul_rn(__uint_as_float(b2 & 0xFFFF0000u), inv),
                                   __fmul_rn(__uint_as_float(b3 << 16), inv),
                                   __fmul_rn(__uint_as_float(b3 & 0xFFFF0000u), inv));
  *reinterpret_cast<uint2*>(K_FP8 + flat_tok * HD + lane * 8) = make_uint2(q0, q1);
  if (lane == 0) K_SC[flat_tok] = sc;
}

// Coalesced NVFP4 -> HK-major FP8 E4M3 K + FP32 K_SC only (for mode `all_pcv` incremental K).
// Grid: ((count + 7) / 8, HK), Block: 256 (8 warps = 8 tokens of K per CTA).
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_k_fp8_impl(const unsigned char* __restrict__ KC,
                                                       unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                                                       int t0, int count, int HK, int tok_stride, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x) * 8 + warp;
  if (idx >= count) return;
  const int tok = t0 + idx;
  const int hk = static_cast<int>(blockIdx.y);
  const size_t off = kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const unsigned char* src = KC + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  const uint32_t m01 = bf16x2_absmax(b0, b1);
  const uint32_t m23 = bf16x2_absmax(b2, b3);
  const uint32_t m = bf16x2_absmax(m01, m23);
  float am = fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
  const bool nz = (am > 1e-30f);
  const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
  const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
  const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b0 << 16), inv),
                                   __fmul_rn(__uint_as_float(b0 & 0xFFFF0000u), inv),
                                   __fmul_rn(__uint_as_float(b1 << 16), inv),
                                   __fmul_rn(__uint_as_float(b1 & 0xFFFF0000u), inv));
  const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b2 << 16), inv),
                                   __fmul_rn(__uint_as_float(b2 & 0xFFFF0000u), inv),
                                   __fmul_rn(__uint_as_float(b3 << 16), inv),
                                   __fmul_rn(__uint_as_float(b3 & 0xFFFF0000u), inv));
  const size_t flat_tok = static_cast<size_t>(hk) * tok_stride + tok;
  *reinterpret_cast<uint2*>(K_FP8 + flat_tok * HD + lane * 8) = make_uint2(q0, q1);
  if (lane == 0) K_SC[flat_tok] = sc;
}

// Per-Channel-V Pass 1: reduce max_{t in [0, lim)} |V[hk, t, d]| into zero-initialized V_AMAX_U32[hk, d].
// Grid: (min(32, cdiv(lim, 8)), HK), Block: 256 (8 warps, lane handles 8 consecutive dims).
template <bool PAGED>
__device__ __forceinline__ void kv4_v_pcv_amax_impl(const unsigned char* __restrict__ VC,
                                                    unsigned int* __restrict__ V_AMAX_U32, int lim, int HK,
                                                    Pg pg = {}) {
  __shared__ uint32_t s_am[8][32][4];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int hk = static_cast<int>(blockIdx.y);
  const int stride = static_cast<int>(gridDim.x) * 8;
  uint32_t am0 = 0u, am1 = 0u, am2 = 0u, am3 = 0u;
  for (int tok = static_cast<int>(blockIdx.x) * 8 + warp; tok < lim; tok += stride) {
    const unsigned char* src = VC + kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
    const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
    const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
    uint32_t b0, b1, b2, b3;
    kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
    am0 = bf16x2_absmax(am0, b0);
    am1 = bf16x2_absmax(am1, b1);
    am2 = bf16x2_absmax(am2, b2);
    am3 = bf16x2_absmax(am3, b3);
  }
  s_am[warp][lane][0] = am0;
  s_am[warp][lane][1] = am1;
  s_am[warp][lane][2] = am2;
  s_am[warp][lane][3] = am3;
  __syncthreads();
  if (warp == 0) {
    uint32_t m0 = s_am[0][lane][0], m1 = s_am[0][lane][1], m2 = s_am[0][lane][2], m3 = s_am[0][lane][3];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
      m0 = bf16x2_absmax(m0, s_am[w][lane][0]);
      m1 = bf16x2_absmax(m1, s_am[w][lane][1]);
      m2 = bf16x2_absmax(m2, s_am[w][lane][2]);
      m3 = bf16x2_absmax(m3, s_am[w][lane][3]);
    }
    unsigned int* dst = V_AMAX_U32 + static_cast<size_t>(hk) * HD + lane * 8;
    const uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const unsigned int u0 = ms[j] << 16;
      const unsigned int u1 = ms[j] & 0xFFFF0000u;
      if (u0) atomicMax(dst + 2 * j + 0, u0);
      if (u1) atomicMax(dst + 2 * j + 1, u1);
    }
  }
}

// Per-Channel-V Pass 2: quantize V[0..lim) to HK-major FP8 E4M3 using exact V_AMAX_U32[hk, d] and emit V_PCV_SC[hk, d].
// Grid: (cdiv(lim, 8), HK), Block: 256 (8 warps = 8 tokens per CTA).
template <bool PAGED>
__device__ __forceinline__ void kv4_v_pcv_quant_impl(const unsigned char* __restrict__ VC,
                                                     const unsigned int* __restrict__ V_AMAX_U32,
                                                     unsigned char* __restrict__ V_FP8,
                                                     float* __restrict__ V_PCV_SC, int lim, int HK, int tok_stride,
                                                     Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int tok = static_cast<int>(blockIdx.x) * 8 + warp;
  const int hk = static_cast<int>(blockIdx.y);
  const unsigned int* am_ptr = V_AMAX_U32 + static_cast<size_t>(hk) * HD + lane * 8;
  const uint4 a0 = __ldg(reinterpret_cast<const uint4*>(am_ptr));
  const uint4 a1 = __ldg(reinterpret_cast<const uint4*>(am_ptr + 4));
  const float am[8] = {__uint_as_float(a0.x), __uint_as_float(a0.y), __uint_as_float(a0.z), __uint_as_float(a0.w),
                       __uint_as_float(a1.x), __uint_as_float(a1.y), __uint_as_float(a1.z), __uint_as_float(a1.w)};
  float inv[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) inv[i] = (am[i] > 1e-30f) ? __fdiv_rn(448.0f, am[i]) : 0.0f;
  if (blockIdx.x == 0 && warp == 0) {
    float* sc_dst = V_PCV_SC + static_cast<size_t>(hk) * HD + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) sc_dst[i] = (am[i] > 1e-30f) ? __fmul_rn(am[i], 1.0f / 448.0f) : 0.0f;
  }
  if (tok >= lim) return;
  const unsigned char* src = VC + kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b0 << 16), inv[0]),
                                   __fmul_rn(__uint_as_float(b0 & 0xFFFF0000u), inv[1]),
                                   __fmul_rn(__uint_as_float(b1 << 16), inv[2]),
                                   __fmul_rn(__uint_as_float(b1 & 0xFFFF0000u), inv[3]));
  const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b2 << 16), inv[4]),
                                   __fmul_rn(__uint_as_float(b2 & 0xFFFF0000u), inv[5]),
                                   __fmul_rn(__uint_as_float(b3 << 16), inv[6]),
                                   __fmul_rn(__uint_as_float(b3 & 0xFFFF0000u), inv[7]));
  const size_t flat_tok = static_cast<size_t>(hk) * tok_stride + tok;
  *reinterpret_cast<uint2*>(V_FP8 + flat_tok * HD + lane * 8) = make_uint2(q0, q1);
}

// Coalesced single-pass NVFP4 -> HK-major FP8 E4M3 K + K_SC + Hadamard-256 per-token FP8 E4M3 V + V_SC (mode `mxf8_hv`).
// 100% causal (zero cross-token BOS pollution), bit-identical to thor_kv4::prep_lut_body(hk_mode=4).
// Grid: ((count + 3) / 4, HK), Block: 256 (8 warps = 4 tokens x {K_FP8, HV_FP8} per CTA).
template <bool PAGED>
__device__ __forceinline__ void kv4_dequant_hv_fp8_impl(const unsigned char* __restrict__ KC,
                                                        const unsigned char* __restrict__ VC,
                                                        unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                                                        unsigned char* __restrict__ V_FP8, float* __restrict__ V_SC,
                                                        int t0, int count, int HK, int tok_stride, Pg pg = {}) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int idx = static_cast<int>(blockIdx.x) * 4 + (warp >> 1);
  if (idx >= count) return;
  const int is_v = warp & 1;
  const int tok = t0 + idx;
  const int hk = static_cast<int>(blockIdx.y);
  const size_t off = kv4_tok_byte_off<PAGED>(tok, hk, HK, pg);
  const unsigned char* src = (is_v == 0 ? KC : VC) + off;
  const uint32_t qw = __ldg(reinterpret_cast<const uint32_t*>(src) + lane);
  const uint8_t sf8 = __ldg(src + 128 + (lane >> 1));
  uint32_t b0, b1, b2, b3;
  kv4_unpack8_bf16(qw, sf8, b0, b1, b2, b3);
  const size_t flat_tok = static_cast<size_t>(hk) * tok_stride + tok;
  constexpr unsigned FULL = 0xffffffffu;
  if (!is_v) {
    const uint32_t m01 = bf16x2_absmax(b0, b1);
    const uint32_t m23 = bf16x2_absmax(b2, b3);
    const uint32_t m = bf16x2_absmax(m01, m23);
    float am = fmaxf(__uint_as_float(m << 16), __uint_as_float(m & 0xFFFF0000u));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(FULL, am, o));
    const bool nz = (am > 1e-30f);
    const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
    const float inv = nz ? __fdiv_rn(448.0f, am) : 0.0f;
    const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b0 << 16), inv),
                                     __fmul_rn(__uint_as_float(b0 & 0xFFFF0000u), inv),
                                     __fmul_rn(__uint_as_float(b1 << 16), inv),
                                     __fmul_rn(__uint_as_float(b1 & 0xFFFF0000u), inv));
    const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(__uint_as_float(b2 << 16), inv),
                                     __fmul_rn(__uint_as_float(b2 & 0xFFFF0000u), inv),
                                     __fmul_rn(__uint_as_float(b3 << 16), inv),
                                     __fmul_rn(__uint_as_float(b3 & 0xFFFF0000u), inv));
    *reinterpret_cast<uint2*>(K_FP8 + flat_tok * HD + lane * 8) = make_uint2(q0, q1);
    if (lane == 0) K_SC[flat_tok] = sc;
    return;
  }
  // 8-step normalized FWHT H_256 (3 local butterflies + 5 shfl_xor butterflies, 1/16 norm) + per-token E4M3 V.
  float v[8] = {
      __uint_as_float(b0 << 16), __uint_as_float(b0 & 0xFFFF0000u),
      __uint_as_float(b1 << 16), __uint_as_float(b1 & 0xFFFF0000u),
      __uint_as_float(b2 << 16), __uint_as_float(b2 & 0xFFFF0000u),
      __uint_as_float(b3 << 16), __uint_as_float(b3 & 0xFFFF0000u),
  };
#pragma unroll
  for (int i = 0; i < 8; i += 2) {
    const float a = __fadd_rn(v[i], v[i + 1]);
    const float b = __fsub_rn(v[i], v[i + 1]);
    v[i] = a;
    v[i + 1] = b;
  }
#pragma unroll
  for (int i = 0; i < 8; i += 4) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const float a = __fadd_rn(v[i + j], v[i + j + 2]);
      const float b = __fsub_rn(v[i + j], v[i + j + 2]);
      v[i + j] = a;
      v[i + j + 2] = b;
    }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const float a = __fadd_rn(v[j], v[j + 4]);
    const float b = __fsub_rn(v[j], v[j + 4]);
    v[j] = a;
    v[j + 4] = b;
  }
#pragma unroll
  for (int d = 1; d <= 16; d <<= 1) {
    const bool hi = (lane & d) != 0;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const float o = __shfl_xor_sync(FULL, v[e], d);
      v[e] = hi ? __fsub_rn(o, v[e]) : __fadd_rn(v[e], o);
    }
  }
  float am_raw = 0.0f;
#pragma unroll
  for (int e = 0; e < 8; ++e) am_raw = fmaxf(am_raw, fabsf(v[e]));
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) am_raw = fmaxf(am_raw, __shfl_xor_sync(FULL, am_raw, o));
  const float am = __fmul_rn(am_raw, 0.0625f);
  const bool nz = (am > 1e-30f);
  const float sc = nz ? __fmul_rn(am, 1.0f / 448.0f) : 0.0f;
  const float inv = nz ? __fdiv_rn(448.0f, am_raw) : 0.0f;
  const uint32_t q0 = f4_to_e4m3x4(__fmul_rn(v[0], inv), __fmul_rn(v[1], inv),
                                   __fmul_rn(v[2], inv), __fmul_rn(v[3], inv));
  const uint32_t q1 = f4_to_e4m3x4(__fmul_rn(v[4], inv), __fmul_rn(v[5], inv),
                                   __fmul_rn(v[6], inv), __fmul_rn(v[7], inv));
  *reinterpret_cast<uint2*>(V_FP8 + flat_tok * HD + lane * 8) = make_uint2(q0, q1);
  if (lane == 0) V_SC[flat_tok] = sc;
}
#endif

// Dynamic-SMEM 1-warp-per-row 4-key-block union_d8 (~18.5 KiB @ 32K for GR=16; ~10.3 KiB @ 32K for GR=8, 0 spills).
// Supports both legacy full key IDs (idw > 0) and compact 512-block IDs (idw < 0, stride = -idw).
template <int GR_N = GR, int UMAX_N = UMAX, int BW_N = BW, int T_UN = T_UNION>
__device__ __forceinline__ void union_impl(const int* __restrict__ IDS, const int* __restrict__ NKR,
                                           const int* __restrict__ SPR, const int* __restrict__ POS0, int rows, int idw,
                                           int* __restrict__ PT, int* __restrict__ SEQK, uint32_t* __restrict__ BITS,
                                           int dyn_mw) {
  extern __shared__ __align__(128) unsigned char sm_u[];
  uint32_t* bm = reinterpret_cast<uint32_t*>(sm_u);
  int* pre = reinterpret_cast<int*>(bm + dyn_mw);
  uint32_t* rb = reinterpret_cast<uint32_t*>(pre + dyn_mw);
  int* wsum = reinterpret_cast<int*>(rb + GR_N * UNION_RB_W);
  const int g = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
  const int r0 = g * GR_N, nr = min(GR_N, rows - r0), p0 = POS0[0];
  const bool compact = idw < 0;
  const int id_stride = compact ? -idw : idw;
  constexpr unsigned FULL = 0xffffffffu;
  const int max_blk = (p0 + r0 + nr + 3) >> 2;
  const int active_mw = max(1, min(dyn_mw, (max_blk + 31) >> 5));
  const int wpt = (active_mw + T_UN - 1) / T_UN;
  for (int w = tid; w < active_mw; w += T_UN) bm[w] = 0u;
  __syncthreads();

  // Pass 1: GR_N warps process the GR_N rows in parallel (1 warp per row).
  if (wp < nr) {
    const int r = r0 + wp;
    if (SPR[r]) {
      const int n = NKR[r];
      const int n_blk = (n + 3) >> 2;
      const int* id = IDS + static_cast<long long>(r) * id_stride;
      for (int bi = lane; bi < n_blk; bi += 32) {
        const int b = compact ? __ldg(id + bi) : (__ldg(id + 4 * bi) >> 2);
        atomicOr(&bm[b >> 5], 1u << (b & 31));
      }
    } else {
      const int nb = (p0 + r + 1 + 3) >> 2;
      const int nw = min(active_mw, (nb + 31) >> 5);
      for (int w = lane; w < nw; w += 32) {
        atomicOr(&bm[w], nb - 32 * w >= 32 ? FULL : (1u << (nb - 32 * w)) - 1u);
      }
    }
  }
  __syncthreads();

  const int w0 = tid * wpt;
  const int w1 = min(active_mw, w0 + wpt);
  int c = 0;
  for (int w = w0; w < w1; ++w) c += __popc(bm[w]);
  int x = c;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(FULL, x, o);
    if (lane >= o) x += y;
  }
  if (lane == 31) wsum[wp] = x;
  __syncthreads();
  if (wp == 0) {
    int s = lane < T_UN / 32 ? wsum[lane] : 0;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int y = __shfl_up_sync(FULL, s, o);
      if (lane >= o) s += y;
    }
    if (lane < T_UN / 32) wsum[lane] = s;
  }
  __syncthreads();

  const int excl = x - c + (wp ? wsum[wp - 1] : 0), U = wsum[T_UN / 32 - 1];
  int* const pt = PT + static_cast<long long>(g) * UMAX_N;
  int run = excl;
  for (int w = w0; w < w1; ++w) {
    pre[w] = run;
    uint32_t m = bm[w];
    const int cu = __popc(m);
    int k = run;
    while (m) {
      pt[k++] = 32 * w + __ffs(m) - 1;
      m &= m - 1;
    }
    run += cu;
  }
  const int pad = min(UMAX_N, ((U + 15) & ~15));
  for (int k = U + tid; k < pad; k += T_UN) pt[k] = 0;
  const int words = min(BW_N, (((4 * U + 63) >> 6) << 1));
  __syncthreads();

  // Pass 2: 100%-coalesced transposed BITS_T [g, tile, half(0=lo,1=hi), row_j(0..GR_N-1)] uint32 (32/32 B loads & stores).
  if (words > 0) {
    uint32_t* const bits_grp = BITS + static_cast<long long>(g) * GR_N * BW_N;
    const bool is_sparse = (wp < nr) && (SPR[r0 + wp] != 0);
    const int n_row = is_sparse ? NKR[r0 + wp] : 0;
    const int n_full = n_row >> 2;
    const int tail = n_row & 3;
    const bool use_reg = is_sparse && (n_full <= 512);
    int ub_reg[16];
    int ub_tail = -1;
    if (use_reg) {
      const int* id = IDS + static_cast<long long>(r0 + wp) * id_stride;
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        const int bi = lane + 32 * k;
        if (bi < n_full) {
          const int b = compact ? __ldg(id + bi) : (__ldg(id + 4 * bi) >> 2);
          const int w = b >> 5;
          ub_reg[k] = pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u));
        } else {
          ub_reg[k] = -1;
        }
      }
      if (tail > 0 && lane == 0) {
        const int b = compact ? __ldg(id + n_full) : (__ldg(id + 4 * n_full) >> 2);
        const int w = b >> 5;
        ub_tail = pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u));
      }
    }

    for (int wb = 0; wb < words; wb += UNION_RB_W) {
      const int wlen = min(UNION_RB_W, words - wb);
      const int n_u4 = (wlen * GR_N) >> 2;
      for (int i = tid; i < n_u4; i += T_UN) {
        *reinterpret_cast<uint4*>(rb + 4 * i) = make_uint4(0u, 0u, 0u, 0u);
      }
      __syncthreads();
      if (wp < nr) {
        if (use_reg) {
#pragma unroll
          for (int k = 0; k < 16; ++k) {
            const int ub = ub_reg[k];
            if (ub >= 0) {
              const int uw = ub >> 3;
              if (uw >= wb && uw < wb + wlen) atomicOr(&rb[(uw - wb) * GR_N + wp], 0xFu << (4 * (ub & 7)));
            }
          }
          if (tail > 0 && lane == 0 && ub_tail >= 0) {
            const int uw = ub_tail >> 3;
            if (uw >= wb && uw < wb + wlen) {
              atomicOr(&rb[(uw - wb) * GR_N + wp], ((1u << tail) - 1u) << (4 * (ub_tail & 7)));
            }
          }
        } else if (is_sparse) {
          const int* id = IDS + static_cast<long long>(r0 + wp) * id_stride;
          for (int bi = lane; bi < n_full; bi += 32) {
            const int b = compact ? __ldg(id + bi) : (__ldg(id + 4 * bi) >> 2);
            const int w = b >> 5;
            const int ub = pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u));
            const int uw = ub >> 3;
            if (uw >= wb && uw < wb + wlen) atomicOr(&rb[(uw - wb) * GR_N + wp], 0xFu << (4 * (ub & 7)));
          }
          if (tail > 0 && lane == 0) {
            const int b = compact ? __ldg(id + n_full) : (__ldg(id + 4 * n_full) >> 2);
            const int w = b >> 5;
            const int ub = pre[w] + __popc(bm[w] & ((1u << (b & 31)) - 1u));
            const int uw = ub >> 3;
            if (uw >= wb && uw < wb + wlen) {
              atomicOr(&rb[(uw - wb) * GR_N + wp], ((1u << tail) - 1u) << (4 * (ub & 7)));
            }
          }
        } else {
          // Dense row: direct register bitmask construction, ZERO atomics!
          const int last = p0 + r0 + wp;
          for (int wi = lane; wi < wlen; wi += 32) {
            const int w_glob = wb + wi;
            uint32_t mask = 0u;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
              const int s = 8 * w_glob + q;
              if (s < U) {
                const int kmax = last - 4 * __ldg(pt + s);
                if (kmax >= 0) mask |= ((1u << min(4, kmax + 1)) - 1u) << (4 * q);
              }
            }
            rb[wi * GR_N + wp] = mask;
          }
        }
      }
      __syncthreads();
      for (int i = tid; i < n_u4; i += T_UN) {
        *reinterpret_cast<uint4*>(bits_grp + wb * GR_N + 4 * i) = *reinterpret_cast<const uint4*>(rb + 4 * i);
      }
      if (wb + UNION_RB_W < words) __syncthreads();
    }
  }
  if (tid == 0) SEQK[g] = 4 * U;
}

// 100% lossless BF16 / NVFP4 tcgen05 forward attention (mode `off` + >36K KV4 fallback).
// 416 threads = 8 softmax warps (2 WGs: keys 0..31/O[0..127] & keys 32..63/O[128..255]) + 4 loader + 1 MMA.
template <bool KV4, bool PAGED, bool HK_MAJOR, bool SPLIT_OUT>
__device__ __forceinline__ void fwd_impl(const __nv_bfloat16* __restrict__ Q, const void* __restrict__ KC_raw,
                                         const void* __restrict__ VC_raw, const int* __restrict__ PT,
                                         const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                         __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE,
                                         int cap, int hk_stride_toks = 0, Pg pg = {}, SplitSpec sp = {},
                                         const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int grp, hk;
  bool is_split = false;
  int slice_idx = 0, sub = 0, split_s = 1;
  if constexpr (SPLIT_OUT) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < sp.n_full) {
      hk = bid / sp.g_groups;
      grp = (sp.g_groups - 1) - (bid - hk * sp.g_groups);
    } else {
      is_split = true;
      slice_idx = bid - sp.n_full;
      split_s = sp.split_s;
      const int slot = slice_idx / split_s;
      sub = slice_idx - slot * split_s;
      const int task = sp.n_full + slot;
      hk = task / sp.g_groups;
      grp = (sp.g_groups - 1) - (task - hk * sp.g_groups);
    }
  } else {
    grp = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    hk = static_cast<int>(blockIdx.y);
  }

  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  const int t_beg = is_split ? ((ntiles * sub) / split_s) : 0;
  const int t_end = is_split ? ((ntiles * (sub + 1)) / split_s) : ntiles;
  const int n_steps = t_end - t_beg;
  if (n_steps <= 0) {
    if constexpr (SPLIT_OUT) {
      if (is_split && warp < 4) {
        sp.pm[static_cast<size_t>(slice_idx) * 128 + tid] = -INFINITY;
        sp.pl[static_cast<size_t>(slice_idx) * 128 + tid] = 0.0f;
      }
    }
    return;
  }

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS;
  const uint32_t b_vf = b_ke + 8 * KS;
  const uint32_t b_ve = b_vf + 8 * VS;
  const uint32_t b_sf = b_ve + 8 * VS;
  const uint32_t b_se = b_sf + 16;
  const uint32_t b_pf = b_se + 16;
  const uint32_t b_or = b_pf + 16;
  uint32_t* slot_p = reinterpret_cast<uint32_t*>(sm_f + S_BAR + NBAR * 8);
  float* const s_mmax_all = reinterpret_cast<float*>(sm_f + S_EX_BF16);
  uint32_t* const s_p_k_mask = reinterpret_cast<uint32_t*>(sm_f + S_EX_BF16 + S_SM_MMAX_B);

  if (tid == 0) {
    bar_init(b_qr, 8);
    for (int i = 0; i < KS; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    for (int i = 0; i < 2; ++i) {
      bar_init(b_sf + 8 * i, 1);
      bar_init(b_se + 8 * i, 8);
      bar_init(b_pf + 8 * i, 8);
      bar_init(b_or + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 12) tm_alloc(su32(slot_p), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot_p;

  const int r0 = grp * GR;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX;
  constexpr unsigned FULL = 0xffffffffu;

  if (warp < 8) {
    const int wg = warp >> 2;
    const int q = warp & 3;
    const int m_row = 32 * q + lane;
    const int row_j = m_row >> 3, head_i = m_row & 7, r = r0 + row_j;
    const bool valid = r < rows;
    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t tO_half = tm + lane_off + T_O + wg * 128;
    const uint32_t tQ_half = tm + lane_off + T_Q + wg * 64;
    {
      const __nv_bfloat16* qp = valid ? (Q + (static_cast<long long>(r) * H + hk * G + head_i) * HD + wg * 128) : nullptr;
      for (int c = 0; c < 2; ++c) {
        uint32_t v[32];
        if (valid) {
#pragma unroll
          for (int g4 = 0; g4 < 8; ++g4) {
            const uint4 w = ld_cs_v4(qp + c * 64 + g4 * 8);
            v[4 * g4 + 0] = w.x; v[4 * g4 + 1] = w.y; v[4 * g4 + 2] = w.z; v[4 * g4 + 3] = w.w;
          }
        } else {
#pragma unroll
          for (int i = 0; i < 32; ++i) v[i] = 0u;
        }
        st32(tQ_half + 32 * c, v);
      }
      st_wait();
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_qr);
    }

    const uint32_t* const bits_grp = BITS + static_cast<long long>(grp) * GR * BW;
    const float scale_log2e = __fmul_rn(SCALE, 1.4426950408889634f);
    float m_run = -INFINITY;
    float l_run_half = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
      const int tile = t_beg + step;
      const int sb = step & 1;
      const uint32_t tS_half = tm + lane_off + (sb ? T_S1 : T_S0) + wg * 32;
      const uint32_t bm32 = __ldg(bits_grp + (tile * 2 + wg) * GR + row_j);
      unsigned char* const p_row = sm_f + S_P + sb * P_BUF + m_row * 128;

      bar_wait(b_sf + 8 * sb, (step >> 1) & 1);
      tc_after();
      const uint32_t w_bm = __reduce_or_sync(FULL, bm32);

      uint32_t raw[32];
      if (w_bm != 0u) ld32(tS_half, raw);
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_se + 8 * sb);

      float tm_max_half = -INFINITY;
      if (w_bm != 0u) {
#pragma unroll
        for (int q4 = 0; q4 < 8; ++q4) {
          if (((w_bm >> (4 * q4)) & 0xFu) != 0u) {
            const uint32_t bm_nib = (bm32 >> (4 * q4)) & 0xFu;
            if (bm_nib == 0xFu) {
              const float m01 = fmaxf(__uint_as_float(raw[4 * q4 + 0]), __uint_as_float(raw[4 * q4 + 1]));
              const float m23 = fmaxf(__uint_as_float(raw[4 * q4 + 2]), __uint_as_float(raw[4 * q4 + 3]));
              tm_max_half = fmaxf(tm_max_half, fmaxf(m01, m23));
            } else if (bm_nib != 0u) {
              const float v0 = (bm_nib & 1u) ? __uint_as_float(raw[4 * q4 + 0]) : -INFINITY;
              const float v1 = (bm_nib & 2u) ? __uint_as_float(raw[4 * q4 + 1]) : -INFINITY;
              const float v2 = (bm_nib & 4u) ? __uint_as_float(raw[4 * q4 + 2]) : -INFINITY;
              const float v3 = (bm_nib & 8u) ? __uint_as_float(raw[4 * q4 + 3]) : -INFINITY;
              tm_max_half = fmaxf(tm_max_half, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
            }
          }
        }
      }

      float* const s_mmax_cur = s_mmax_all + sb * 256;
      s_mmax_cur[wg * 128 + m_row] = tm_max_half;
      sm_sync_wg();
      const float tm_max_raw = fmaxf(s_mmax_cur[m_row], s_mmax_cur[128 + m_row]);
      const float tm_max = (tm_max_raw == -INFINITY) ? -INFINITY : __fmul_rn(tm_max_raw, scale_log2e);

      float next_m = m_run;
      float alpha = 1.0f;
      bool need_rescale = false;
      if (tm_max != -INFINITY) {
        if (m_run == -INFINITY) {
          next_m = tm_max;
          alpha = 0.0f;
          need_rescale = false;
        } else if (__fsub_rn(tm_max, m_run) > LAZY_M_THRESH) {
          next_m = tm_max;
          alpha = ex2_approx(__fsub_rn(m_run, next_m));
          need_rescale = true;
        }
      }

      if (step >= 2) bar_wait(b_or + 8 * sb, ((step - 2) >> 1) & 1);

      const uint64_t nm2 = dup_f32x2(-next_m);
      const uint64_t sc2 = dup_f32x2(scale_log2e);
      uint64_t sum_p2 = 0ull;
      uint32_t my_k_mask = 0u;
      if (w_bm == 0u) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int cg = wg * 4 + c;
          *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int cg = wg * 4 + c;
          const uint32_t w_byte = (w_bm >> (8 * c)) & 0xFFu;
          if (w_byte == 0u) {
            *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
          } else {
            const uint32_t bm_byte = (bm32 >> (8 * c)) & 0xFFu;
            uint32_t w[4];
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
              const uint32_t w_nib = (w_byte >> (4 * nh)) & 0xFu;
              if (w_nib == 0u) {
                w[2 * nh + 0] = 0u;
                w[2 * nh + 1] = 0u;
              } else {
                const uint32_t bm_nib = (bm_byte >> (4 * nh)) & 0xFu;
                const int b0 = 8 * c + 4 * nh;
                if (bm_nib == 0xFu) {
                  const uint64_t e01 = fma_f32x2(raw[b0 + 0], raw[b0 + 1], sc2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[b0 + 2], raw[b0 + 3], sc2, nm2);
                  const float p0 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01)));
                  const float p1 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32)));
                  const float p2 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23)));
                  const float p3 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32)));
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  w[2 * nh + 0] = pack_bf2(p0, p1);
                  w[2 * nh + 1] = pack_bf2(p2, p3);
                } else if (bm_nib == 0u) {
                  w[2 * nh + 0] = 0u;
                  w[2 * nh + 1] = 0u;
                } else {
                  const uint64_t e01 = fma_f32x2(raw[b0 + 0], raw[b0 + 1], sc2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[b0 + 2], raw[b0 + 3], sc2, nm2);
                  const float p0 = (bm_nib & 1u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01))) : 0.0f;
                  const float p1 = (bm_nib & 2u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32))) : 0.0f;
                  const float p2 = (bm_nib & 4u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23))) : 0.0f;
                  const float p3 = (bm_nib & 8u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32))) : 0.0f;
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  w[2 * nh + 0] = pack_bf2(p0, p1);
                  w[2 * nh + 1] = pack_bf2(p2, p3);
                }
              }
            }
            if ((w[0] | w[1] | w[2] | w[3]) != 0u) my_k_mask |= (1u << (wg * 2 + (c >> 1)));
            *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
          }
        }
      }
      const float sum_p = __fadd_rn(__uint_as_float(static_cast<uint32_t>(sum_p2)),
                                    __uint_as_float(static_cast<uint32_t>(sum_p2 >> 32)));
      l_run_half = __fmaf_rn(l_run_half, alpha, sum_p);
      m_run = next_m;

      const uint32_t warp_k_mask = __reduce_or_sync(FULL, my_k_mask);
      if (lane == 0) s_p_k_mask[sb * 8 + warp] = warp_k_mask;

      if (step > 0 && __any_sync(FULL, need_rescale)) {
        const int pb = (step - 1) & 1;
        bar_wait(b_or + 8 * pb, ((step - 1) >> 1) & 1);
        tc_after();
        rescale_tmem_o_half(tO_half, need_rescale ? alpha : 1.0f);
        tc_before();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_pf + 8 * sb);
    }

    {
      const int lb = (n_steps - 1) & 1;
      bar_wait(b_or + 8 * lb, ((n_steps - 1) >> 1) & 1);
      tc_after();
      float* const s_l_ex = s_mmax_all + (n_steps & 1) * 256;
      s_l_ex[wg * 128 + m_row] = l_run_half;
      sm_sync_wg();
      const float l_run = __fadd_rn(s_l_ex[m_row], s_l_ex[128 + m_row]);
      if constexpr (SPLIT_OUT) {
        const int ep_bid = static_cast<int>(blockIdx.x);
        if (ep_bid >= sp.n_full) {
          epilogue_split_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, m_run, l_run, nullptr, sp,
                                          ep_bid - sp.n_full);
        } else {
          const int ep_hk = ep_bid / sp.g_groups;
          const int ep_r0 = ((sp.g_groups - 1) - (ep_bid - ep_hk * sp.g_groups)) * GR;
          epilogue_bf16_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, l_run, 1.0f, nullptr, OUT, ep_r0, rows, H,
                                         ep_hk, GATE_P, gate_pw);
        }
      } else {
        epilogue_bf16_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, l_run, 1.0f, nullptr, OUT, r0, rows, H, hk,
                                       GATE_P, gate_pw);
      }
    }
  } else if (warp < 12) {
    const int lw = warp - 8;
    const int kc = lane >> 3, col8 = lane & 7;
    if constexpr (!KV4) {
      const __nv_bfloat16* KC = reinterpret_cast<const __nv_bfloat16*>(KC_raw);
      const __nv_bfloat16* VC = reinterpret_cast<const __nv_bfloat16*>(VC_raw);
      const size_t kstride = HK_MAJOR ? static_cast<size_t>(HD * 2) : (static_cast<size_t>(HK) * HD * 2);
      const size_t hk_elem_off = HK_MAJOR ? (static_cast<size_t>(hk) * hk_stride_toks * HD) : (static_cast<size_t>(hk) * HD);
      const unsigned char* kbase = reinterpret_cast<const unsigned char*>(KC + hk_elem_off + kc * 64 + col8 * 8);
      const unsigned char* vbase = reinterpret_cast<const unsigned char*>(VC + hk_elem_off + kc * 64 + col8 * 8);
      auto load_blk4 = [&](int tile_idx) -> int4 {
        return __ldg(reinterpret_cast<const int4*>(pt + tile_idx * 16 + lw * 4));
      };
      auto issue_kv = [&](const unsigned char* src_base, uint32_t dst_stage, int tile_idx, int4 b4) {
        const uint32_t dst_base = dst_stage + kc * 8192;
        const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
        const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
        const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
        if (tile_full) {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int key0 = blk[b] * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int n = lw * 16 + b * 4 + j;
              const int kid = key0 + j;
              const size_t byte_off = HK_MAJOR ? (static_cast<size_t>(kid) << 9) : (static_cast<size_t>(kid) * kstride);
              cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), src_base + byte_off);
            }
          }
        } else {
#pragma unroll
          for (int b = 0; b < 4; ++b) {
            const int key0 = blk[b] * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int n = lw * 16 + b * 4 + j;
              const int kid = key0 + j;
              const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
              const size_t byte_off = HK_MAJOR ? (static_cast<size_t>(ok ? kid : 0) << 9)
                                               : (static_cast<size_t>(ok ? kid : 0) * kstride);
              cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), src_base + byte_off, ok);
            }
          }
        }
        cp_commit();
      };

      const int4 b_cur = load_blk4(t_beg);
      issue_kv(kbase, base + S_K, t_beg, b_cur);
      issue_kv(vbase, base + S_V, t_beg, b_cur);
      int4 b_nxt = (n_steps > 1) ? load_blk4(t_beg + 1) : make_int4(0, 0, 0, 0);
      if (n_steps > 1) {
        issue_kv(kbase, base + S_K + K_STG, t_beg + 1, b_nxt);
      }

      for (int step = 0; step < n_steps; ++step) {
        const int k_slot = step % KS;
        const int v_slot = step % VS;
        const int4 b_after = (step + 2 < n_steps) ? load_blk4(t_beg + step + 2) : make_int4(0, 0, 0, 0);
        if (step + 1 < n_steps) {
          cp_wait2();
        } else {
          cp_wait1();
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

        if (step + 1 < n_steps) {
          const int ns = step + 1;
          const int nv_slot = ns % VS;
          bar_wait(b_ve + 8 * nv_slot, ((ns / VS) & 1) ^ 1);
          issue_kv(vbase, base + S_V + nv_slot * V_STG, t_beg + ns, b_nxt);
          cp_wait2();
        } else {
          cp_wait0();
        }
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_vf + 8 * v_slot);

        if (step + 2 < n_steps) {
          const int ns2 = step + 2;
          const int nk_slot = ns2 % KS;
          b_nxt = b_after;
          bar_wait(b_ke + 8 * nk_slot, ((ns2 / KS) & 1) ^ 1);
          issue_kv(kbase, base + S_K + nk_slot * K_STG, t_beg + ns2, b_nxt);
        }
      }
    } else {
      const unsigned char* KC = reinterpret_cast<const unsigned char*>(KC_raw);
      const unsigned char* VC = reinterpret_cast<const unsigned char*>(VC_raw);
      const size_t kstride = static_cast<size_t>(HK) * KV4_B;
      const size_t hk_off = static_cast<size_t>(hk) * KV4_B;
      const size_t pg_stride = PAGED ? static_cast<size_t>(pg.ps) * 2 : 0;
      const bool p2 = PAGED && ((pg.ptok & (pg.ptok - 1)) == 0);
      const int pshift = PAGED ? (__ffs(pg.ptok) - 1) : 0;
      const unsigned pmask = PAGED ? static_cast<unsigned>(pg.ptok - 1) : 0u;
      const int sf_lane = lane >> 1;
      const uint32_t raw0_a = base + S_RAW + lw * RAW_WARP;
      const uint32_t raw1_a = base + S_RAW + RAW_STG + lw * RAW_WARP;
      unsigned char* const raw0_p = sm_f + S_RAW + lw * RAW_WARP;
      unsigned char* const raw1_p = sm_f + S_RAW + RAW_STG + lw * RAW_WARP;
      size_t* const off_sm = reinterpret_cast<size_t*>(sm_f + S_OFF) + lw * 16;
      uint8_t* const ok_sm = sm_f + S_OK + lw * 16;

      auto prep_tile_offs = [&](int tile_idx) {
        if (lane < 16) {
          const int b = lane >> 2, j = lane & 3;
          const int n = lw * 16 + lane;
          const int key0 = __ldg(pt + tile_idx * 16 + lw * 4 + b) * 4;
          const int kid = key0 + j;
          const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
          size_t off = 0;
          if (ok) {
            if constexpr (PAGED) {
              const unsigned uk = static_cast<unsigned>(kid);
              const int pg_id = p2 ? static_cast<int>(uk >> pshift) : (kid / pg.ptok);
              const int pg_in = p2 ? static_cast<int>(uk & pmask) : (kid % pg.ptok);
              off = static_cast<size_t>(__ldg(pg.pt + pg_id)) * pg_stride +
                    static_cast<size_t>(pg_in) * kstride + hk_off;
            } else {
              off = static_cast<size_t>(kid) * kstride + hk_off;
            }
          }
          off_sm[lane] = off;
          ok_sm[lane] = ok ? 1u : 0u;
        }
        __syncwarp();
      };

      auto issue_raw = [&](const unsigned char* src_base, uint32_t dst_raw_a) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int idx = 4 * b + kc;
          const bool ok = ok_sm[idx] != 0u;
          cp16z(dst_raw_a + idx * 128 + col8 * 16, src_base + off_sm[idx] + col8 * 16, ok);
        }
        if (lane < 16) {
          const bool ok = ok_sm[lane] != 0u;
          cp16z(dst_raw_a + RAW_CODES + lane * 16, src_base + off_sm[lane] + 128, ok);
        }
        cp_commit();
      };

      auto unpack_raw = [&](const unsigned char* src_raw_p, uint32_t dst_stage_off) {
        unsigned char* const dst_base = sm_f + dst_stage_off + kc * 8192;
        const unsigned char* const sf_base = src_raw_p + RAW_CODES;
#pragma unroll
        for (int idx = 0; idx < 16; idx += 2) {
          const uint32_t qw0 = *reinterpret_cast<const uint32_t*>(src_raw_p + idx * 128 + lane * 4);
          const uint32_t qw1 = *reinterpret_cast<const uint32_t*>(src_raw_p + (idx + 1) * 128 + lane * 4);
          const uint16_t spair = static_cast<uint16_t>(sf_base[idx * 16 + sf_lane]) |
                                 (static_cast<uint16_t>(sf_base[(idx + 1) * 16 + sf_lane]) << 8);
          uint32_t p01;
          asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(p01) : "h"(spair));
          const uint32_t sbf0 = __byte_perm(p01, p01, 0x1010);
          const uint32_t sbf1 = __byte_perm(p01, p01, 0x3232);
          uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
          kv4_unpack8_bf16_scaled(qw0, sbf0, a0, a1, a2, a3);
          kv4_unpack8_bf16_scaled(qw1, sbf1, b0, b1, b2, b3);
          const int n0 = lw * 16 + idx;
          const int n1 = n0 + 1;
          *reinterpret_cast<uint4*>(dst_base + n0 * 128 + ((col8 ^ (n0 & 7)) << 4)) = make_uint4(a0, a1, a2, a3);
          *reinterpret_cast<uint4*>(dst_base + n1 * 128 + ((col8 ^ (n1 & 7)) << 4)) = make_uint4(b0, b1, b2, b3);
        }
      };

      prep_tile_offs(t_beg);
      issue_raw(KC, raw0_a);
      for (int step = 0; step < n_steps; ++step) {
        const int k_slot = step % KS;
        const int v_slot = step % VS;
        issue_raw(VC, raw1_a);
        cp_wait1();
        __syncwarp();
        bar_wait(b_ke + 8 * k_slot, ((step / KS) & 1) ^ 1);
        unpack_raw(raw0_p, S_K + k_slot * K_STG);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

        if (step + 1 < n_steps) {
          prep_tile_offs(t_beg + step + 1);
          issue_raw(KC, raw0_a);
          cp_wait1();
        } else {
          cp_wait0();
        }
        __syncwarp();
        bar_wait(b_ve + 8 * v_slot, ((step / VS) & 1) ^ 1);
        unpack_raw(raw1_p, S_V + v_slot * V_STG);
        proxy_fence();
        __syncwarp();
        if (lane == 0) bar_arrive(b_vf + 8 * v_slot);
      }
    }
  } else {
    const uint32_t id_qk = idesc_bf16(BT, 0);
    const uint32_t id_pv = idesc_bf16(256, 1);
    bool o_initialized = false;
    auto run_pv_step = [&](int pstep) {
      const int pb = pstep & 1, v_slot = pstep % VS;
      bar_wait(b_pf + 8 * pb, (pstep >> 1) & 1);
      bar_wait(b_vf + 8 * v_slot, (pstep / VS) & 1);
      uint32_t km = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) km |= s_p_k_mask[pb * 8 + w];
      if (km != 0u) {
        tc_after();
        const uint32_t p_addr = base + S_P + pb * P_BUF;
        const uint32_t v_addr = base + S_V + v_slot * V_STG;
#pragma unroll
        for (int k = 0; k < BT / 16; ++k) {
          if ((km >> k) & 1u) {
            mma_s(tm + T_O, sdesc128_km(p_addr + k * 32),
                  sdesc128_mn(v_addr + k * 2048, 8192u, 1024u), id_pv, o_initialized ? 1u : 0u);
            o_initialized = true;
          }
        }
        commit_e(b_ve + 8 * v_slot);
        commit_e(b_or + 8 * pb);
      } else {
        if (lane == 0) bar_arrive(b_ve + 8 * v_slot);
        if (o_initialized) {
          commit_e(b_or + 8 * pb);
        } else {
          if (lane == 0) bar_arrive(b_or + 8 * pb);
        }
      }
    };

    bar_wait(b_qr, 0);
    tc_after();
    for (int step = 0; step < n_steps; ++step) {
      const int k_slot = step % KS, sb = step & 1;
      bar_wait(b_se + 8 * sb, ((step >> 1) & 1) ^ 1);
      bar_wait(b_kf + 8 * k_slot, (step / KS) & 1);
      tc_after();
      const uint32_t tS = tm + (sb ? T_S1 : T_S0);
      const uint32_t ks_addr = base + S_K + k_slot * K_STG;
#pragma unroll
      for (int k = 0; k < HD / 16; ++k) {
        mma_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * k_slot);
      commit_e(b_sf + 8 * sb);
      if (step > 0) run_pv_step(step - 1);
    }
    run_pv_step(n_steps - 1);
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 12) tm_dealloc(tm, 512);
#else
  __trap();
#endif
}

// DEFAULT Hybrid FP8-QK (516 TF kind::f8f6f4) + exact BF16-PV (kind::f16) forward attention (`TF_THOR_ATTN_FP8=qk`).
// 416T = 8 softmax warps (2 WGs: keys 0..31/O[0..127] & keys 32..63/O[128..255]) + 4 loader + 1 MMA.
// Coalesced BITS_T, async cp16 K_SC, prefetched int4 pt, LDS.128 sk4 + FMUL2/FFMA2/FADD2, K-slice zero-P skip, coalesced epilogue.
template <bool SPLIT_OUT>
__device__ __forceinline__ void fwd_impl_qk_fp8(const __nv_bfloat16* __restrict__ Q,
                                                const unsigned char* __restrict__ Q_FP8,
                                                const float* __restrict__ Q_SC,
                                                const unsigned char* __restrict__ K_FP8,
                                                const float* __restrict__ K_SC,
                                                const __nv_bfloat16* __restrict__ V_BF16,
                                                const int* __restrict__ PT, const int* __restrict__ SEQK,
                                                const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT,
                                                int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                                SplitSpec sp = {},
                                                const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int grp, hk;
  bool is_split = false;
  int slice_idx = 0, sub = 0, split_s = 1;
  if constexpr (SPLIT_OUT) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < sp.n_full) {
      hk = bid / sp.g_groups;
      grp = (sp.g_groups - 1) - (bid - hk * sp.g_groups);
    } else {
      is_split = true;
      slice_idx = bid - sp.n_full;
      split_s = sp.split_s;
      const int slot = slice_idx / split_s;
      sub = slice_idx - slot * split_s;
      const int task = sp.n_full + slot;
      hk = task / sp.g_groups;
      grp = (sp.g_groups - 1) - (task - hk * sp.g_groups);
    }
  } else {
    grp = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    hk = static_cast<int>(blockIdx.y);
  }

  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  const int t_beg = is_split ? ((ntiles * sub) / split_s) : 0;
  const int t_end = is_split ? ((ntiles * (sub + 1)) / split_s) : ntiles;
  const int n_steps = t_end - t_beg;
  if (n_steps <= 0) {
    if constexpr (SPLIT_OUT) {
      if (is_split && warp < 4) {
        sp.pm[static_cast<size_t>(slice_idx) * 128 + tid] = -INFINITY;
        sp.pl[static_cast<size_t>(slice_idx) * 128 + tid] = 0.0f;
      }
    }
    return;
  }

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR_QK;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS_QK;
  const uint32_t b_vf = b_ke + 8 * KS_QK;
  const uint32_t b_ve = b_vf + 8 * VS_QK;
  const uint32_t b_sf = b_ve + 8 * VS_QK;
  const uint32_t b_se = b_sf + 16;
  const uint32_t b_pf = b_se + 16;
  const uint32_t b_or = b_pf + 16;
  uint32_t* slot_p = reinterpret_cast<uint32_t*>(sm_f + S_BAR_QK + NBAR_QK * 8);
  float* const s_mmax_all = reinterpret_cast<float*>(sm_f + S_EX_QK);
  uint32_t* const s_p_k_mask = reinterpret_cast<uint32_t*>(sm_f + S_EX_QK + S_SM_MMAX_B);

  if (tid == 0) {
    bar_init(b_qr, 8);
    for (int i = 0; i < KS_QK; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS_QK; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    for (int i = 0; i < 2; ++i) {
      bar_init(b_sf + 8 * i, 1);
      bar_init(b_se + 8 * i, 8);
      bar_init(b_pf + 8 * i, 8);
      bar_init(b_or + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 12) tm_alloc(su32(slot_p), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot_p;

  const int r0 = grp * GR;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX;
  constexpr unsigned FULL = 0xffffffffu;

  if (warp < 8) {
    const int wg = warp >> 2;
    const int q = warp & 3;
    const int m_row = 32 * q + lane;
    const int row_j = m_row >> 3, head_i = m_row & 7, r = r0 + row_j;
    const bool valid = r < rows;
    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t tO_half = tm + lane_off + T_O + wg * 128;
    const uint32_t tQ_half = tm + lane_off + T_Q + wg * 32;
    const float sq_scale_log2e = load_q_fp8_to_tmem_half(tQ_half, wg, m_row, s_mmax_all, Q, Q_FP8, Q_SC, r, H, hk,
                                                         head_i, valid, SCALE);
    tc_before();
    __syncwarp();
    if (lane == 0) bar_arrive(b_qr);

    const uint32_t* const bits_grp = BITS + static_cast<long long>(grp) * GR * BW;
    float m_run = -INFINITY;
    float l_run_half = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
      const int tile = t_beg + step;
      const int sb = step & 1;
      const uint32_t tS_half = tm + lane_off + (sb ? T_S1 : T_S0) + wg * 32;
      const uint32_t bm32 = __ldg(bits_grp + (tile * 2 + wg) * GR + row_j);
      unsigned char* const p_row = sm_f + S_P_QK + sb * P_BUF + m_row * 128;

      bar_wait(b_sf + 8 * sb, (step >> 1) & 1);
      tc_after();
      const uint32_t w_bm = __reduce_or_sync(FULL, bm32);

      uint32_t raw[32];
      if (w_bm != 0u) ld32(tS_half, raw);
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_se + 8 * sb);

      // Apply per-key K scale via 128-bit float4 LDS + Blackwell FMUL2 with 4-key nibble skip & depth-2 max tree.
      const float4* const sk4_p =
          reinterpret_cast<const float4*>(sm_f + S_KS_QK) + (step & (SC_RING - 1)) * 16 + wg * 8;
      float tm_max_half = -INFINITY;
      if (w_bm != 0u) {
#pragma unroll
        for (int q4 = 0; q4 < 8; ++q4) {
          if (((w_bm >> (4 * q4)) & 0xFu) != 0u) {
            const float4 sk4 = sk4_p[q4];
            mul_f32x2(raw[4 * q4 + 0], raw[4 * q4 + 1], pack_f32x2(sk4.x, sk4.y));
            mul_f32x2(raw[4 * q4 + 2], raw[4 * q4 + 3], pack_f32x2(sk4.z, sk4.w));
            const uint32_t bm_nib = (bm32 >> (4 * q4)) & 0xFu;
            if (bm_nib == 0xFu) {
              const float m01 = fmaxf(__uint_as_float(raw[4 * q4 + 0]), __uint_as_float(raw[4 * q4 + 1]));
              const float m23 = fmaxf(__uint_as_float(raw[4 * q4 + 2]), __uint_as_float(raw[4 * q4 + 3]));
              tm_max_half = fmaxf(tm_max_half, fmaxf(m01, m23));
            } else if (bm_nib != 0u) {
              const float v0 = (bm_nib & 1u) ? __uint_as_float(raw[4 * q4 + 0]) : -INFINITY;
              const float v1 = (bm_nib & 2u) ? __uint_as_float(raw[4 * q4 + 1]) : -INFINITY;
              const float v2 = (bm_nib & 4u) ? __uint_as_float(raw[4 * q4 + 2]) : -INFINITY;
              const float v3 = (bm_nib & 8u) ? __uint_as_float(raw[4 * q4 + 3]) : -INFINITY;
              tm_max_half = fmaxf(tm_max_half, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
            }
          }
        }
      }

      float* const s_mmax_cur = s_mmax_all + sb * 256;
      s_mmax_cur[wg * 128 + m_row] = tm_max_half;
      sm_sync_wg();
      const float tm_max_raw = fmaxf(s_mmax_cur[m_row], s_mmax_cur[128 + m_row]);
      const float tm_max = (tm_max_raw == -INFINITY) ? -INFINITY : __fmul_rn(tm_max_raw, sq_scale_log2e);

      float next_m = m_run;
      float alpha = 1.0f;
      bool need_rescale = false;
      if (tm_max != -INFINITY) {
        if (m_run == -INFINITY) {
          next_m = tm_max;
          alpha = 0.0f;
          need_rescale = false;
        } else if (__fsub_rn(tm_max, m_run) > LAZY_M_THRESH) {
          next_m = tm_max;
          alpha = ex2_approx(__fsub_rn(m_run, next_m));
          need_rescale = true;
        }
      }

      if (step >= 2) bar_wait(b_or + 8 * sb, ((step - 2) >> 1) & 1);

      const uint64_t nm2 = dup_f32x2(-next_m);
      const uint64_t sq2 = dup_f32x2(sq_scale_log2e);
      uint64_t sum_p2 = 0ull;
      uint32_t my_k_mask = 0u;
      if (w_bm == 0u) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int cg = wg * 4 + c;
          *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int cg = wg * 4 + c;
          const uint32_t w_byte = (w_bm >> (8 * c)) & 0xFFu;
          if (w_byte == 0u) {
            *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(0u, 0u, 0u, 0u);
          } else {
            const uint32_t bm_byte = (bm32 >> (8 * c)) & 0xFFu;
            uint32_t w[4];
#pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
              const uint32_t w_nib = (w_byte >> (4 * nh)) & 0xFu;
              if (w_nib == 0u) {
                w[2 * nh + 0] = 0u;
                w[2 * nh + 1] = 0u;
              } else {
                const uint32_t bm_nib = (bm_byte >> (4 * nh)) & 0xFu;
                const int b0 = 8 * c + 4 * nh;
                if (bm_nib == 0xFu) {
                  const uint64_t e01 = fma_f32x2(raw[b0 + 0], raw[b0 + 1], sq2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[b0 + 2], raw[b0 + 3], sq2, nm2);
                  const float p0 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01)));
                  const float p1 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32)));
                  const float p2 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23)));
                  const float p3 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32)));
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  w[2 * nh + 0] = pack_bf2(p0, p1);
                  w[2 * nh + 1] = pack_bf2(p2, p3);
                } else if (bm_nib == 0u) {
                  w[2 * nh + 0] = 0u;
                  w[2 * nh + 1] = 0u;
                } else {
                  const uint64_t e01 = fma_f32x2(raw[b0 + 0], raw[b0 + 1], sq2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[b0 + 2], raw[b0 + 3], sq2, nm2);
                  const float p0 = (bm_nib & 1u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01))) : 0.0f;
                  const float p1 = (bm_nib & 2u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32))) : 0.0f;
                  const float p2 = (bm_nib & 4u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23))) : 0.0f;
                  const float p3 = (bm_nib & 8u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32))) : 0.0f;
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  w[2 * nh + 0] = pack_bf2(p0, p1);
                  w[2 * nh + 1] = pack_bf2(p2, p3);
                }
              }
            }
            if ((w[0] | w[1] | w[2] | w[3]) != 0u) my_k_mask |= (1u << (wg * 2 + (c >> 1)));
            *reinterpret_cast<uint4*>(p_row + ((cg ^ (m_row & 7)) << 4)) = make_uint4(w[0], w[1], w[2], w[3]);
          }
        }
      }
      const float sum_p = __fadd_rn(__uint_as_float(static_cast<uint32_t>(sum_p2)),
                                    __uint_as_float(static_cast<uint32_t>(sum_p2 >> 32)));
      l_run_half = __fmaf_rn(l_run_half, alpha, sum_p);
      m_run = next_m;

      const uint32_t warp_k_mask = __reduce_or_sync(FULL, my_k_mask);
      if (lane == 0) s_p_k_mask[sb * 8 + warp] = warp_k_mask;

      if (step > 0 && __any_sync(FULL, need_rescale)) {
        const int pb = (step - 1) & 1;
        bar_wait(b_or + 8 * pb, ((step - 1) >> 1) & 1);
        tc_after();
        rescale_tmem_o_half(tO_half, need_rescale ? alpha : 1.0f);
        tc_before();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_pf + 8 * sb);
    }

    {
      const int lb = (n_steps - 1) & 1;
      bar_wait(b_or + 8 * lb, ((n_steps - 1) >> 1) & 1);
      tc_after();
      float* const s_l_ex = s_mmax_all + (n_steps & 1) * 256;
      s_l_ex[wg * 128 + m_row] = l_run_half;
      sm_sync_wg();
      const float l_run = __fadd_rn(s_l_ex[m_row], s_l_ex[128 + m_row]);
      if constexpr (SPLIT_OUT) {
        const int ep_bid = static_cast<int>(blockIdx.x);
        if (ep_bid >= sp.n_full) {
          epilogue_split_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, m_run, l_run, nullptr, sp,
                                          ep_bid - sp.n_full);
        } else {
          const int ep_hk = ep_bid / sp.g_groups;
          const int ep_r0 = ((sp.g_groups - 1) - (ep_bid - ep_hk * sp.g_groups)) * GR;
          epilogue_bf16_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, l_run, 1.0f, nullptr, OUT, ep_r0, rows, H,
                                         ep_hk, GATE_P, gate_pw);
        }
      } else {
        epilogue_bf16_coalesced<false>(sm_f, warp, wg, q, lane, tO_half, l_run, 1.0f, nullptr, OUT, r0, rows, H, hk,
                                       GATE_P, gate_pw);
      }
    }
  } else if (warp < 12) {
    // 4 hybrid loader warps: prefetched int4 pt + tile_full cp16 + async 4x cp16 K_SC + 3-in-flight cp_wait2.
    const int lw = warp - 8;
    const int kpair = lane >> 4;
    const int kc_f8 = (lane >> 3) & 1;
    const int kc_bf = lane >> 3;
    const int col8 = lane & 7;
    const size_t hk_tok_base = static_cast<size_t>(hk) * hk_stride_toks;
    const unsigned char* const kbase = K_FP8 + hk_tok_base * HD + kc_f8 * 128 + col8 * 16;
    const float* const ks_base = K_SC + hk_tok_base;
    const unsigned char* const vbase =
        reinterpret_cast<const unsigned char*>(V_BF16 + hk_tok_base * HD + kc_bf * 64 + col8 * 8);
    const bool ksc_aligned = (hk_stride_toks & 3) == 0;

    auto load_blk4 = [&](int tile_idx) -> int4 {
      return __ldg(reinterpret_cast<const int4*>(pt + tile_idx * 16 + lw * 4));
    };

    auto issue_k_fp8 = [&](uint32_t dst_stage, int tile_idx, int4 b4, int step_idx) {
      const uint32_t dst_base = dst_stage + kc_f8 * 8192;
      const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
      const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
      const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
      const int sc_off = (step_idx & (SC_RING - 1)) * BT;
      if (tile_full) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), kbase + (static_cast<size_t>(kid) << 8));
          }
        }
        if (lane < 4) {
          const int my_blk = (lane == 0) ? b4.x : (lane == 1) ? b4.y : (lane == 2) ? b4.z : b4.w;
          const int n0 = lw * 16 + lane * 4;
          const int key0 = my_blk * 4;
          if (ksc_aligned) {
            cp16(base + S_KS_QK + (sc_off + n0) * 4, ks_base + key0);
          } else {
            float* const dst4 = reinterpret_cast<float*>(sm_f + S_KS_QK) + sc_off + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst4[j] = __ldg(ks_base + key0 + j);
          }
        }
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  kbase + (static_cast<size_t>(ok ? kid : 0) << 8), ok);
          }
        }
        if (lane < 4) {
          const int my_blk = (lane == 0) ? b4.x : (lane == 1) ? b4.y : (lane == 2) ? b4.z : b4.w;
          const int n0 = lw * 16 + lane * 4;
          const int key0 = my_blk * 4;
          if (ksc_aligned && (tile_idx * BT + n0 + 3 < seqk) && (key0 + 3 < cap)) {
            cp16(base + S_KS_QK + (sc_off + n0) * 4, ks_base + key0);
          } else {
            float* const dst4 = reinterpret_cast<float*>(sm_f + S_KS_QK) + sc_off + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const bool ok = (tile_idx * BT + n0 + j < seqk) && (key0 + j < cap);
              dst4[j] = ok ? __ldg(ks_base + key0 + j) : 0.0f;
            }
          }
        }
      }
      cp_commit();
    };

    auto issue_v_bf16 = [&](uint32_t dst_stage, int tile_idx, int4 b4) {
      const uint32_t dst_base = dst_stage + kc_bf * 8192;
      const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
      const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
      const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
      if (tile_full) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), vbase + (static_cast<size_t>(kid) << 9));
          }
        }
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  vbase + (static_cast<size_t>(ok ? kid : 0) << 9), ok);
          }
        }
      }
      cp_commit();
    };

    const int4 b_cur = load_blk4(t_beg);
    issue_k_fp8(base + S_K_QK, t_beg, b_cur, 0);
    issue_v_bf16(base + S_V_QK, t_beg, b_cur);
    int4 b_nxt = (n_steps > 1) ? load_blk4(t_beg + 1) : make_int4(0, 0, 0, 0);
    if (n_steps > 1) {
      issue_k_fp8(base + S_K_QK + K_STG_FP8, t_beg + 1, b_nxt, 1);
    }

    for (int step = 0; step < n_steps; ++step) {
      const int k_slot = step % KS_QK;
      const int v_slot = step % VS_QK;
      const int4 b_after = (step + 2 < n_steps) ? load_blk4(t_beg + step + 2) : make_int4(0, 0, 0, 0);
      if (step + 1 < n_steps) {
        cp_wait2();
      } else {
        cp_wait1();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

      if (step + 1 < n_steps) {
        const int ns = step + 1;
        const int nv_slot = ns % VS_QK;
        bar_wait(b_ve + 8 * nv_slot, ((ns / VS_QK) & 1) ^ 1);
        issue_v_bf16(base + S_V_QK + nv_slot * V_STG, t_beg + ns, b_nxt);
        cp_wait2();
      } else {
        cp_wait0();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_vf + 8 * v_slot);

      if (step + 2 < n_steps) {
        const int ns2 = step + 2;
        const int nk_slot = ns2 % KS_QK;
        b_nxt = b_after;
        bar_wait(b_ke + 8 * nk_slot, ((ns2 / KS_QK) & 1) ^ 1);
        issue_k_fp8(base + S_K_QK + nk_slot * K_STG_FP8, t_beg + ns2, b_nxt, ns2);
      }
    }
  } else {
    // Hybrid MMA warp: 8 x 516 TF FP8 QK + up to 4 x 258 TF exact BF16 PV (skips zero-P K-slices).
    const uint32_t id_qk = idesc_fp8(BT, 0);
    const uint32_t id_pv = idesc_bf16(256, 1);
    bool o_initialized = false;
    auto run_pv_step = [&](int pstep) {
      const int pb = pstep & 1, v_slot = pstep % VS_QK;
      bar_wait(b_pf + 8 * pb, (pstep >> 1) & 1);
      bar_wait(b_vf + 8 * v_slot, (pstep / VS_QK) & 1);
      uint32_t km = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) km |= s_p_k_mask[pb * 8 + w];
      if (km != 0u) {
        tc_after();
        const uint32_t p_addr = base + S_P_QK + pb * P_BUF;
        const uint32_t v_addr = base + S_V_QK + v_slot * V_STG;
#pragma unroll
        for (int k = 0; k < BT / 16; ++k) {
          if ((km >> k) & 1u) {
            mma_s(tm + T_O, sdesc128_km(p_addr + k * 32),
                  sdesc128_mn(v_addr + k * 2048, 8192u, 1024u), id_pv, o_initialized ? 1u : 0u);
            o_initialized = true;
          }
        }
        commit_e(b_ve + 8 * v_slot);
        commit_e(b_or + 8 * pb);
      } else {
        if (lane == 0) bar_arrive(b_ve + 8 * v_slot);
        if (o_initialized) {
          commit_e(b_or + 8 * pb);
        } else {
          if (lane == 0) bar_arrive(b_or + 8 * pb);
        }
      }
    };

    bar_wait(b_qr, 0);
    tc_after();
    for (int step = 0; step < n_steps; ++step) {
      const int k_slot = step % KS_QK, sb = step & 1;
      bar_wait(b_se + 8 * sb, ((step >> 1) & 1) ^ 1);
      bar_wait(b_kf + 8 * k_slot, (step / KS_QK) & 1);
      tc_after();
      const uint32_t tS = tm + (sb ? T_S1 : T_S0);
      const uint32_t ks_addr = base + S_K_QK + k_slot * K_STG_FP8;
#pragma unroll
      for (int k = 0; k < HD / 32; ++k) {
        mma_f8_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * k_slot);
      commit_e(b_sf + 8 * sb);
      if (step > 0) run_pv_step(step - 1);
    }
    run_pv_step(n_steps - 1);
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 12) tm_dealloc(tm, 512);
#else
  __trap();
#endif
}

// Opt-in Per-Channel-V 516 TF FP8 K + FP8 V forward attention (`TF_THOR_ATTN_FP8=all_pcv`).
// 416T = 8 softmax warps (2 WGs) + 4 loader + 1 MMA; commutes exact sV[hk, d] to coalesced epilogue (ZERO c_run bug!).
template <bool SPLIT_OUT>
__device__ __forceinline__ void fwd_impl_pcv_fp8(const __nv_bfloat16* __restrict__ Q,
                                                 const unsigned char* __restrict__ Q_FP8,
                                                 const float* __restrict__ Q_SC,
                                                 const unsigned char* __restrict__ K_FP8,
                                                 const unsigned char* __restrict__ V_FP8,
                                                 const float* __restrict__ K_SC,
                                                 const float* __restrict__ V_PCV_SC,
                                                 const int* __restrict__ PT, const int* __restrict__ SEQK,
                                                 const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT,
                                                 int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                                 SplitSpec sp = {},
                                                 const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int grp, hk;
  bool is_split = false;
  int slice_idx = 0, sub = 0, split_s = 1;
  if constexpr (SPLIT_OUT) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < sp.n_full) {
      hk = bid / sp.g_groups;
      grp = (sp.g_groups - 1) - (bid - hk * sp.g_groups);
    } else {
      is_split = true;
      slice_idx = bid - sp.n_full;
      split_s = sp.split_s;
      const int slot = slice_idx / split_s;
      sub = slice_idx - slot * split_s;
      const int task = sp.n_full + slot;
      hk = task / sp.g_groups;
      grp = (sp.g_groups - 1) - (task - hk * sp.g_groups);
    }
  } else {
    grp = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    hk = static_cast<int>(blockIdx.y);
  }

  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  const int t_beg = is_split ? ((ntiles * sub) / split_s) : 0;
  const int t_end = is_split ? ((ntiles * (sub + 1)) / split_s) : ntiles;
  const int n_steps = t_end - t_beg;
  if (n_steps <= 0) {
    if constexpr (SPLIT_OUT) {
      if (is_split && warp < 4) {
        sp.pm[static_cast<size_t>(slice_idx) * 128 + tid] = -INFINITY;
        sp.pl[static_cast<size_t>(slice_idx) * 128 + tid] = 0.0f;
      }
    }
    return;
  }

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR_PCV;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS_FP8;
  const uint32_t b_vf = b_ke + 8 * KS_FP8;
  const uint32_t b_ve = b_vf + 8 * VS_FP8;
  const uint32_t b_sf = b_ve + 8 * VS_FP8;
  const uint32_t b_se = b_sf + 16;
  const uint32_t b_pf = b_se + 16;
  const uint32_t b_or = b_pf + 16;
  uint32_t* slot_p = reinterpret_cast<uint32_t*>(sm_f + S_BAR_PCV + NBAR_PCV * 8);
  float* s_vsc = reinterpret_cast<float*>(sm_f + S_VSC_PCV);
  float* const s_mmax_all = reinterpret_cast<float*>(sm_f + S_EX_PCV);
  uint32_t* const s_p_k_mask = reinterpret_cast<uint32_t*>(sm_f + S_EX_PCV + S_SM_MMAX_B);

  if (tid < HD) s_vsc[tid] = __ldg(V_PCV_SC + static_cast<size_t>(hk) * HD + tid);
  if (tid == 0) {
    bar_init(b_qr, 8);
    for (int i = 0; i < KS_FP8; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS_FP8; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    for (int i = 0; i < 2; ++i) {
      bar_init(b_sf + 8 * i, 1);
      bar_init(b_se + 8 * i, 8);
      bar_init(b_pf + 8 * i, 8);
      bar_init(b_or + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 12) tm_alloc(su32(slot_p), 512);
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot_p;

  const int r0 = grp * GR;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX;
  constexpr unsigned FULL = 0xffffffffu;

  if (warp < 8) {
    const int wg = warp >> 2;
    const int q = warp & 3;
    const int m_row = 32 * q + lane;
    const int row_j = m_row >> 3, head_i = m_row & 7, r = r0 + row_j;
    const bool valid = r < rows;
    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t tO_half = tm + lane_off + T_O + wg * 128;
    const uint32_t tQ_half = tm + lane_off + T_Q + wg * 32;
    const float sq_scale_log2e = load_q_fp8_to_tmem_half(tQ_half, wg, m_row, s_mmax_all, Q, Q_FP8, Q_SC, r, H, hk,
                                                         head_i, valid, SCALE);
    tc_before();
    __syncwarp();
    if (lane == 0) bar_arrive(b_qr);

    const uint32_t* const bits_grp = BITS + static_cast<long long>(grp) * GR * BW;
    const uint64_t sq2 = dup_f32x2(sq_scale_log2e);
    const int sw64 = (m_row >> 1) & 3;
    float m_run = -INFINITY;
    float l_run_half = 0.0f;

    for (int step = 0; step < n_steps; ++step) {
      const int tile = t_beg + step;
      const int sb = step & 1;
      const uint32_t tS_half = tm + lane_off + (sb ? T_S1 : T_S0) + wg * 32;
      const uint32_t bm32 = __ldg(bits_grp + (tile * 2 + wg) * GR + row_j);
      unsigned char* const p_row = sm_f + S_P_PCV + sb * P_BUF_FP8 + m_row * 64;

      bar_wait(b_sf + 8 * sb, (step >> 1) & 1);
      tc_after();
      const uint32_t w_bm = __reduce_or_sync(FULL, bm32);

      uint32_t raw[32];
      if (w_bm != 0u) ld32(tS_half, raw);
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_se + 8 * sb);

      const float4* const sk4_p =
          reinterpret_cast<const float4*>(sm_f + S_KS_PCV) + (step & (SC_RING - 1)) * 16 + wg * 8;
      float tm_max_half = -INFINITY;
      if (w_bm != 0u) {
#pragma unroll
        for (int q4 = 0; q4 < 8; ++q4) {
          if (((w_bm >> (4 * q4)) & 0xFu) != 0u) {
            const float4 sk4 = sk4_p[q4];
            mul_f32x2(raw[4 * q4 + 0], raw[4 * q4 + 1], pack_f32x2(sk4.x, sk4.y));
            mul_f32x2(raw[4 * q4 + 2], raw[4 * q4 + 3], pack_f32x2(sk4.z, sk4.w));
            const uint32_t bm_nib = (bm32 >> (4 * q4)) & 0xFu;
            if (bm_nib == 0xFu) {
              const float m01 = fmaxf(__uint_as_float(raw[4 * q4 + 0]), __uint_as_float(raw[4 * q4 + 1]));
              const float m23 = fmaxf(__uint_as_float(raw[4 * q4 + 2]), __uint_as_float(raw[4 * q4 + 3]));
              tm_max_half = fmaxf(tm_max_half, fmaxf(m01, m23));
            } else if (bm_nib != 0u) {
              const float v0 = (bm_nib & 1u) ? __uint_as_float(raw[4 * q4 + 0]) : -INFINITY;
              const float v1 = (bm_nib & 2u) ? __uint_as_float(raw[4 * q4 + 1]) : -INFINITY;
              const float v2 = (bm_nib & 4u) ? __uint_as_float(raw[4 * q4 + 2]) : -INFINITY;
              const float v3 = (bm_nib & 8u) ? __uint_as_float(raw[4 * q4 + 3]) : -INFINITY;
              tm_max_half = fmaxf(tm_max_half, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
            }
          }
        }
      }

      float* const s_mmax_cur = s_mmax_all + sb * 256;
      s_mmax_cur[wg * 128 + m_row] = tm_max_half;
      sm_sync_wg();
      const float tm_max_raw = fmaxf(s_mmax_cur[m_row], s_mmax_cur[128 + m_row]);
      const float tm_max = (tm_max_raw == -INFINITY) ? -INFINITY : __fmul_rn(tm_max_raw, sq_scale_log2e);

      float next_m = m_run;
      float alpha = 1.0f;
      bool need_rescale = false;
      if (tm_max != -INFINITY) {
        if (m_run == -INFINITY) {
          next_m = tm_max;
          alpha = 0.0f;
          need_rescale = false;
        } else if (__fsub_rn(tm_max, m_run) > LAZY_M_THRESH_PCV) {
          next_m = tm_max;
          alpha = ex2_approx(__fsub_rn(m_run, next_m));
          need_rescale = true;
        }
      }

      if (step >= 2) bar_wait(b_or + 8 * sb, ((step - 2) >> 1) & 1);

      const uint64_t nm2 = dup_f32x2(-next_m);
      uint64_t sum_p2 = 0ull;
      uint32_t my_k_mask = 0u;
      if (w_bm == 0u) {
        *reinterpret_cast<uint4*>(p_row + (((wg * 2 + 0) ^ sw64) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(p_row + (((wg * 2 + 1) ^ sw64) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      } else {
#pragma unroll
        for (int h16 = 0; h16 < 2; ++h16) {
          const int col4 = wg * 2 + h16;
          const uint32_t w_half = (w_bm >> (16 * h16)) & 0xFFFFu;
          if (w_half == 0u) {
            *reinterpret_cast<uint4*>(p_row + ((col4 ^ sw64) << 4)) = make_uint4(0u, 0u, 0u, 0u);
          } else {
            const uint32_t bm_half = (bm32 >> (16 * h16)) & 0xFFFFu;
            uint32_t qv[4];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
              if (((w_half >> (4 * g)) & 0xFu) == 0u) {
                qv[g] = 0u;
              } else {
                const uint32_t b4 = (bm_half >> (4 * g)) & 0xFu;
                const int bi = 16 * h16 + 4 * g;
                if (b4 == 0xFu) {
                  const uint64_t e01 = fma_f32x2(raw[bi + 0], raw[bi + 1], sq2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[bi + 2], raw[bi + 3], sq2, nm2);
                  const float p0 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01)));
                  const float p1 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32)));
                  const float p2 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23)));
                  const float p3 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32)));
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  qv[g] = f4_to_e4m3x4(__fmul_rn(p0, P_FP8_SCALE), __fmul_rn(p1, P_FP8_SCALE),
                                       __fmul_rn(p2, P_FP8_SCALE), __fmul_rn(p3, P_FP8_SCALE));
                } else if (b4 == 0u) {
                  qv[g] = 0u;
                } else {
                  const uint64_t e01 = fma_f32x2(raw[bi + 0], raw[bi + 1], sq2, nm2);
                  const uint64_t e23 = fma_f32x2(raw[bi + 2], raw[bi + 3], sq2, nm2);
                  const float p0 = (b4 & 1u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01))) : 0.0f;
                  const float p1 = (b4 & 2u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32))) : 0.0f;
                  const float p2 = (b4 & 4u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23))) : 0.0f;
                  const float p3 = (b4 & 8u) ? ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32))) : 0.0f;
                  add_f32x2(sum_p2, p0, p1);
                  add_f32x2(sum_p2, p2, p3);
                  qv[g] = f4_to_e4m3x4(__fmul_rn(p0, P_FP8_SCALE), __fmul_rn(p1, P_FP8_SCALE),
                                       __fmul_rn(p2, P_FP8_SCALE), __fmul_rn(p3, P_FP8_SCALE));
                }
              }
            }
            if ((qv[0] | qv[1] | qv[2] | qv[3]) != 0u) my_k_mask |= (1u << wg);
            *reinterpret_cast<uint4*>(p_row + ((col4 ^ sw64) << 4)) = make_uint4(qv[0], qv[1], qv[2], qv[3]);
          }
        }
      }
      const float sum_p = __fadd_rn(__uint_as_float(static_cast<uint32_t>(sum_p2)),
                                    __uint_as_float(static_cast<uint32_t>(sum_p2 >> 32)));
      l_run_half = __fmaf_rn(l_run_half, alpha, sum_p);
      m_run = next_m;

      const uint32_t warp_k_mask = __reduce_or_sync(FULL, my_k_mask);
      if (lane == 0) s_p_k_mask[sb * 8 + warp] = warp_k_mask;

      if (step > 0 && __any_sync(FULL, need_rescale)) {
        const int pb = (step - 1) & 1;
        bar_wait(b_or + 8 * pb, ((step - 1) >> 1) & 1);
        tc_after();
        rescale_tmem_o_half(tO_half, need_rescale ? alpha : 1.0f);
        tc_before();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_pf + 8 * sb);
    }

    {
      const int lb = (n_steps - 1) & 1;
      bar_wait(b_or + 8 * lb, ((n_steps - 1) >> 1) & 1);
      tc_after();
      float* const s_l_ex = s_mmax_all + (n_steps & 1) * 256;
      s_l_ex[wg * 128 + m_row] = l_run_half;
      sm_sync_wg();
      const float l_run = __fadd_rn(s_l_ex[m_row], s_l_ex[128 + m_row]);
      if constexpr (SPLIT_OUT) {
        const bool ep_split = static_cast<int>(blockIdx.x) >= sp.n_full;
        if (ep_split) {
          epilogue_split_coalesced<true>(sm_f, warp, wg, q, lane, tO_half, m_run, l_run, s_vsc, sp,
                                         static_cast<int>(blockIdx.x) - sp.n_full);
        } else {
          epilogue_bf16_coalesced<true>(sm_f, warp, wg, q, lane, tO_half, l_run, INV_P_FP8_SCALE, s_vsc, OUT, r0, rows,
                                        H, hk, GATE_P, gate_pw);
        }
      } else {
        epilogue_bf16_coalesced<true>(sm_f, warp, wg, q, lane, tO_half, l_run, INV_P_FP8_SCALE, s_vsc, OUT, r0, rows, H,
                                      hk, GATE_P, gate_pw);
      }
    }
  } else if (warp < 12) {
    const int lw = warp - 8;
    const int kpair = lane >> 4;
    const int kc = (lane >> 3) & 1;
    const int col8 = lane & 7;
    const size_t hk_tok_base = static_cast<size_t>(hk) * hk_stride_toks;
    const unsigned char* const kbase = K_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const unsigned char* const vbase = V_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const float* const ks_base = K_SC + hk_tok_base;
    const bool ksc_aligned = (hk_stride_toks & 3) == 0;

    auto load_blk4 = [&](int tile_idx) -> int4 {
      return __ldg(reinterpret_cast<const int4*>(pt + tile_idx * 16 + lw * 4));
    };

    auto issue_kv_fp8 = [&](const unsigned char* src_base, uint32_t dst_stage, int tile_idx, int4 b4, bool load_ksc,
                            int step_idx) {
      const uint32_t dst_base = dst_stage + kc * 8192;
      const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
      const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
      const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
      const int sc_off = (step_idx & (SC_RING - 1)) * BT;
      if (tile_full) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), src_base + (static_cast<size_t>(kid) << 8));
          }
        }
        if (load_ksc && lane < 4) {
          const int my_blk = (lane == 0) ? b4.x : (lane == 1) ? b4.y : (lane == 2) ? b4.z : b4.w;
          const int n0 = lw * 16 + lane * 4;
          const int key0 = my_blk * 4;
          if (ksc_aligned) {
            cp16(base + S_KS_PCV + (sc_off + n0) * 4, ks_base + key0);
          } else {
            float* const dst4 = reinterpret_cast<float*>(sm_f + S_KS_PCV) + sc_off + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) dst4[j] = __ldg(ks_base + key0 + j);
          }
        }
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  src_base + (static_cast<size_t>(ok ? kid : 0) << 8), ok);
          }
        }
        if (load_ksc && lane < 4) {
          const int my_blk = (lane == 0) ? b4.x : (lane == 1) ? b4.y : (lane == 2) ? b4.z : b4.w;
          const int n0 = lw * 16 + lane * 4;
          const int key0 = my_blk * 4;
          if (ksc_aligned && (tile_idx * BT + n0 + 3 < seqk) && (key0 + 3 < cap)) {
            cp16(base + S_KS_PCV + (sc_off + n0) * 4, ks_base + key0);
          } else {
            float* const dst4 = reinterpret_cast<float*>(sm_f + S_KS_PCV) + sc_off + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const bool ok = (tile_idx * BT + n0 + j < seqk) && (key0 + j < cap);
              dst4[j] = ok ? __ldg(ks_base + key0 + j) : 0.0f;
            }
          }
        }
      }
      cp_commit();
    };

    const int4 b_cur = load_blk4(t_beg);
    issue_kv_fp8(kbase, base + S_K_PCV, t_beg, b_cur, true, 0);
    issue_kv_fp8(vbase, base + S_V_PCV, t_beg, b_cur, false, 0);
    int4 b_nxt = (n_steps > 1) ? load_blk4(t_beg + 1) : make_int4(0, 0, 0, 0);
    if (n_steps > 1) {
      issue_kv_fp8(kbase, base + S_K_PCV + K_STG_FP8, t_beg + 1, b_nxt, true, 1);
    }

    for (int step = 0; step < n_steps; ++step) {
      const int k_slot = step % KS_FP8;
      const int v_slot = step % VS_FP8;
      const int4 b_after = (step + 2 < n_steps) ? load_blk4(t_beg + step + 2) : make_int4(0, 0, 0, 0);
      if (step + 1 < n_steps) {
        cp_wait2();
      } else {
        cp_wait1();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_kf + 8 * k_slot);

      if (step + 1 < n_steps) {
        const int ns = step + 1;
        const int nv_slot = ns % VS_FP8;
        bar_wait(b_ve + 8 * nv_slot, ((ns / VS_FP8) & 1) ^ 1);
        issue_kv_fp8(vbase, base + S_V_PCV + nv_slot * V_STG_FP8, t_beg + ns, b_nxt, false, ns);
        cp_wait2();
      } else {
        cp_wait0();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_vf + 8 * v_slot);

      if (step + 2 < n_steps) {
        const int ns2 = step + 2;
        const int nk_slot = ns2 % KS_FP8;
        b_nxt = b_after;
        bar_wait(b_ke + 8 * nk_slot, ((ns2 / KS_FP8) & 1) ^ 1);
        issue_kv_fp8(kbase, base + S_K_PCV + nk_slot * K_STG_FP8, t_beg + ns2, b_nxt, true, ns2);
      }
    }
  } else {
    const uint32_t id_qk = idesc_fp8(BT, 0);
    const uint32_t id_pv = idesc_fp8(256, 1);
    bool o_initialized = false;
    auto run_pv_step = [&](int pstep) {
      const int pb = pstep & 1, v_slot = pstep % VS_FP8;
      bar_wait(b_pf + 8 * pb, (pstep >> 1) & 1);
      bar_wait(b_vf + 8 * v_slot, (pstep / VS_FP8) & 1);
      uint32_t km = 0u;
#pragma unroll
      for (int w = 0; w < 8; ++w) km |= s_p_k_mask[pb * 8 + w];
      if (km != 0u) {
        tc_after();
        const uint32_t p_addr = base + S_P_PCV + pb * P_BUF_FP8;
        const uint32_t v_addr = base + S_V_PCV + v_slot * V_STG_FP8;
#pragma unroll
        for (int k = 0; k < BT / 32; ++k) {
          if ((km >> k) & 1u) {
            mma_f8_s(tm + T_O, sdesc64_km(p_addr + k * 32),
                     sdesc128_mn(v_addr + k * 4096, 8192u, 1024u), id_pv, o_initialized ? 1u : 0u);
            o_initialized = true;
          }
        }
        commit_e(b_ve + 8 * v_slot);
        commit_e(b_or + 8 * pb);
      } else {
        if (lane == 0) bar_arrive(b_ve + 8 * v_slot);
        if (o_initialized) {
          commit_e(b_or + 8 * pb);
        } else {
          if (lane == 0) bar_arrive(b_or + 8 * pb);
        }
      }
    };

    bar_wait(b_qr, 0);
    tc_after();
    for (int step = 0; step < n_steps; ++step) {
      const int k_slot = step % KS_FP8, sb = step & 1;
      bar_wait(b_se + 8 * sb, ((step >> 1) & 1) ^ 1);
      bar_wait(b_kf + 8 * k_slot, (step / KS_FP8) & 1);
      tc_after();
      const uint32_t tS = tm + (sb ? T_S1 : T_S0);
      const uint32_t ks_addr = base + S_K_PCV + k_slot * K_STG_FP8;
#pragma unroll
      for (int k = 0; k < HD / 32; ++k) {
        mma_f8_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * k_slot);
      commit_e(b_sf + 8 * sb);
      if (step > 0) run_pv_step(step - 1);
    }
    run_pv_step(n_steps - 1);
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 12) tm_dealloc(tm, 512);
#else
  __trap();
#endif
}

// Hadamard-256 Per-Token V_FP8 + Hardware MXFP8 Block-32 P forward attention (`TF_THOR_ATTN_FP8=mxf8_hv`, W15C 4-WG).
// 672T = 16 softmax warps (4 WGs x 4 q-groups: 16 keys/WG, raw[16], FMUL2/FFMA2/FADD2, per-q & per-(pair,q) barriers,
// 43.8% occ, <=96 regs, 0 spills) + 4 loader warps (KS_M3=4/VS_M3=4, L1-cached K_SC*SCALE*LOG2E & V_SC STS.32) + 1 MMA.
// 516 TF FP8 QK + 516 TF MXFP8 block-scaled PV (b_major=1, scale_vec::1X) + exact H_256^T epilogue.
// When FAST_PV=true (`TF_THOR_V15_DSA_FAST_PV=1`), loader warps normalize V_SC per 32-key half (`bar.sync 13, 128`)
// into uniform UE8M0 `e_sf` + `v_norm <= 32.0`, eliminating `bar_sync_pair2`, `s_amax`, Pass 2, and `s_ep` transpose
// with LAZY_M_THRESH_FAST=3.5 (max p*v_norm = 362 <= 448, ZERO overflow/underflow).
template <bool SPLIT_OUT, bool EPIQ_MXF8 = false, bool FAST_PV = false, bool NOBAR_V16 = false>
__device__ __forceinline__ void fwd_impl_mxf8_hv(const __nv_bfloat16* __restrict__ Q,
                                                 const unsigned char* __restrict__ Q_FP8,
                                                 const float* __restrict__ Q_SC,
                                                 const unsigned char* __restrict__ K_FP8,
                                                 const unsigned char* __restrict__ V_FP8,
                                                 const float* __restrict__ K_SC,
                                                 const float* __restrict__ V_SC,
                                                 const int* __restrict__ PT, const int* __restrict__ SEQK,
                                                 const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT,
                                                 int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                                 SplitSpec sp = {},
                                                 const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0,
                                                 uint8_t* __restrict__ X_Q = nullptr,
                                                 uint8_t* __restrict__ X_SF = nullptr, int row_off = 0) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int grp, hk;
  bool is_split = false;
  int slice_idx = 0, sub = 0, split_s = 1;
  if constexpr (SPLIT_OUT) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < sp.n_full) {
      hk = bid / sp.g_groups;
      grp = (sp.g_groups - 1) - (bid - hk * sp.g_groups);
    } else {
      is_split = true;
      slice_idx = bid - sp.n_full;
      split_s = sp.split_s;
      const int slot = slice_idx / split_s;
      sub = slice_idx - slot * split_s;
      const int task = sp.n_full + slot;
      hk = task / sp.g_groups;
      grp = (sp.g_groups - 1) - (task - hk * sp.g_groups);
    }
  } else {
    grp = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    hk = static_cast<int>(blockIdx.y);
  }

  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  const int t_beg = is_split ? ((ntiles * sub) / split_s) : 0;
  const int t_end = is_split ? ((ntiles * (sub + 1)) / split_s) : ntiles;
  const int n_steps = t_end - t_beg;
  if (n_steps <= 0) {
    if constexpr (SPLIT_OUT) {
      if (is_split && warp < 4) {
        sp.pm[static_cast<size_t>(slice_idx) * 128 + tid] = -INFINITY;
        sp.pl[static_cast<size_t>(slice_idx) * 128 + tid] = 0.0f;
      }
    }
    return;
  }

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR_M3;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS_M3;
  const uint32_t b_vf = b_ke + 8 * KS_M3;
  const uint32_t b_ve = b_vf + 8 * VS_M3;
  const uint32_t b_sf = b_ve + 8 * VS_M3;
  const uint32_t b_se = b_sf + 16;
  const uint32_t b_pf = b_se + 16;
  const uint32_t b_or = b_pf + 16;
  uint32_t* slot_p = reinterpret_cast<uint32_t*>(sm_f + S_BAR_M3 + NBAR_M3 * 8);
  float* const s_mmax_all = reinterpret_cast<float*>(sm_f + S_EX_M3);
  float* const s_amax_all = reinterpret_cast<float*>(sm_f + S_EX_M3 + S_SM_MMAX_4WG_B);
  uint32_t* const s_p_k_mask = reinterpret_cast<uint32_t*>(sm_f + S_EX_M3 + S_SM_MMAX_4WG_B + S_SM_AMAX_4WG_B);
  uint32_t* const s_ep_all = reinterpret_cast<uint32_t*>(sm_f + S_EP_M3);
  float* const s_vmax4_fast = reinterpret_cast<float*>(sm_f + S_EP_M3);
  uint8_t* const s_ev_fast = reinterpret_cast<uint8_t*>(sm_f + S_EP_M3 + SC_RING * 4 * 4);

  // Initialize both SFA atoms (1,024 B) + static SFB_ONES atom (512 B) to 127u (UE8M0 = 1.0) once.
  if (tid < 96) {
    reinterpret_cast<uint4*>(sm_f + S_SFA_M3)[tid] = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (tid == 0) {
    bar_init(b_qr, 16);
    for (int i = 0; i < KS_M3; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS_M3; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    for (int i = 0; i < 2; ++i) {
      bar_init(b_sf + 8 * i, 1);
      bar_init(b_se + 8 * i, 16);
      bar_init(b_pf + 8 * i, 16);
      bar_init(b_or + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 20) tm_alloc(su32(slot_p), 512);
  proxy_fence();
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot_p;

  const int r0 = grp * GR;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX;
  constexpr unsigned FULL = 0xffffffffu;

  if (warp < 16) {
    const int wg = warp >> 2;             // 0..3 (4 WGs x 16 keys = 64 keys)
    const int pair = wg >> 1;             // 0 (Block 0: keys 0..31) or 1 (Block 1: keys 32..63)
    const int half_in_pair = wg & 1;      // 0 (lo 16 keys of block) or 1 (hi 16 keys of block)
    const int q = warp & 3;               // 0..3 (TMEM datapath group 32*q..32*q+31, SMSP q)
    const int m_row = 32 * q + lane;
    const int row_j = m_row >> 3, head_i = m_row & 7, r = r0 + row_j;
    const bool valid = r < rows;
    const uint32_t lane_off = (uint32_t)(32 * q) << 16;
    const uint32_t tO_qtr = tm + lane_off + T_O + wg * 64;
    const uint32_t tQ_qtr = tm + lane_off + T_Q + wg * 16;
    const float sQ = load_q_fp8_to_tmem_qtr(sm_f, warp, wg, q, lane, m_row, tQ_qtr, s_mmax_all, Q, Q_FP8, Q_SC, r0, r,
                                            rows, H, hk, head_i, valid);
    const uint64_t sq2 = dup_f32x2(sQ);
    tc_before();
    __syncwarp();
    if (lane == 0) bar_arrive(b_qr);

    const uint32_t* const bits_grp = BITS + static_cast<long long>(grp) * GR * BW;
    const uint32_t* const bits_row = bits_grp + pair * GR + row_j;
    const int sw64 = (m_row >> 1) & 3;
    const int ep_idx = pair * 32 + q * 8 + (lane >> 2);
    const bool ep_writer = (lane & 3) == 0;
    float m_run = -INFINITY;
    float l_run_qtr = 0.0f;

    // Software-pipeline bm32 one tile ahead so L2/DRAM load overlaps the softmax step.
    uint32_t bm32_cur;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(bm32_cur) : "l"(bits_row + static_cast<long long>(t_beg) * (2 * GR)));

    for (int step = 0; step < n_steps; ++step) {
      const int tile = t_beg + step;
      const int sb = step & 1;
      const uint32_t tS_qtr = tm + lane_off + (sb ? T_S1 : T_S0) + wg * 16;
      const uint32_t bm32 = bm32_cur;
      const int nxt_tile = (step + 1 < n_steps) ? (tile + 1) : tile;
      uint32_t bm32_nxt;
      asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(bm32_nxt) : "l"(bits_row + static_cast<long long>(nxt_tile) * (2 * GR)));
      unsigned char* const p_row = sm_f + S_P_M3 + sb * P_BUF_FP8 + m_row * 64;

      bar_wait(b_sf + 8 * sb, (step >> 1) & 1);
      tc_after();
      // Both warps of (pair, q) read the exact same bm32 -> identical w_bm32, w_bm16, w_bm16_peer across 64 threads!
      const uint32_t w_bm32 = __reduce_or_sync(FULL, bm32);
      const uint32_t bm16 = half_in_pair ? (bm32 >> 16) : (bm32 & 0xFFFFu);
      const uint32_t w_bm16 = half_in_pair ? (w_bm32 >> 16) : (w_bm32 & 0xFFFFu);
      const uint32_t w_bm16_peer = half_in_pair ? (w_bm32 & 0xFFFFu) : (w_bm32 >> 16);

      uint32_t raw[16];
      if (w_bm16 != 0u) ld16(tS_qtr, raw);
      tc_before();
      __syncwarp();
      if (lane == 0) bar_arrive(b_se + 8 * sb);

      const int sc_slot4 = (step & (SC_RING - 1)) * 16 + wg * 4;
      const uint4* const sk4_p = reinterpret_cast<const uint4*>(sm_f + S_KS_M3) + sc_slot4;
      float tm_max_qtr = -INFINITY;
      if (w_bm16 != 0u) {
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
          if (((w_bm16 >> (4 * q4)) & 0xFu) != 0u) {
            const uint4 sk_u4 = sk4_p[q4];
            mul_f32x2(raw[4 * q4 + 0], raw[4 * q4 + 1],
                      static_cast<uint64_t>(sk_u4.x) | (static_cast<uint64_t>(sk_u4.y) << 32));
            mul_f32x2(raw[4 * q4 + 2], raw[4 * q4 + 3],
                      static_cast<uint64_t>(sk_u4.z) | (static_cast<uint64_t>(sk_u4.w) << 32));
            const uint32_t bm_nib = (bm16 >> (4 * q4)) & 0xFu;
            const float v0 = (bm_nib & 1u) ? __uint_as_float(raw[4 * q4 + 0]) : -INFINITY;
            const float v1 = (bm_nib & 2u) ? __uint_as_float(raw[4 * q4 + 1]) : -INFINITY;
            const float v2 = (bm_nib & 4u) ? __uint_as_float(raw[4 * q4 + 2]) : -INFINITY;
            const float v3 = (bm_nib & 8u) ? __uint_as_float(raw[4 * q4 + 3]) : -INFINITY;
            tm_max_qtr = fmaxf(tm_max_qtr, fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)));
          }
        }
      }

      float* const s_mmax_cur = s_mmax_all + sb * 512;
      s_mmax_cur[wg * 128 + m_row] = tm_max_qtr;
      bar_sync_q4(q);
      const float m01 = fmaxf(s_mmax_cur[m_row], s_mmax_cur[128 + m_row]);
      const float m23 = fmaxf(s_mmax_cur[256 + m_row], s_mmax_cur[384 + m_row]);
      const float tm_max_raw = fmaxf(m01, m23);
      const float tm_max = (tm_max_raw == -INFINITY) ? -INFINITY : __fmul_rn(tm_max_raw, sQ);

      constexpr float M_THRESH = FAST_PV ? LAZY_M_THRESH_FAST : LAZY_M_THRESH;
      float next_m = m_run;
      float alpha = 1.0f;
      bool need_rescale = false;
      if (tm_max != -INFINITY) {
        if (m_run == -INFINITY) {
          next_m = tm_max;
          alpha = 0.0f;
          need_rescale = false;
        } else if (__fsub_rn(tm_max, m_run) > M_THRESH) {
          next_m = tm_max;
          alpha = ex2_approx(__fsub_rn(m_run, next_m));
          need_rescale = true;
        }
      }

      if (step >= 2) bar_wait(b_or + 8 * sb, ((step - 2) >> 1) & 1);

      const uint4* const vs4_p = reinterpret_cast<const uint4*>(sm_f + S_VS_M3) + sc_slot4;
      uint32_t* const s_ep_cur = s_ep_all + sb * 64;
      uint4* const p_dst = reinterpret_cast<uint4*>(p_row + ((wg ^ sw64) << 4));
      const float neg_next_m = (next_m == -INFINITY) ? 0.0f : -next_m;
      uint64_t sum_p2 = 0ull;
      uint32_t my_k_mask = 0u;

      if (w_bm16 == 0u) {
        *p_dst = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (!FAST_PV) {
          if (w_bm16_peer == 0u && half_in_pair == 0 && ep_writer) s_ep_cur[ep_idx] = 0x7f7f7f7fu;
        }
      } else if constexpr (FAST_PV) {
        // V15-P3b Single-pass Softmax -> E4M3 -> STS.128 (zero bar_sync_pair2, zero s_amax, zero Pass 2, zero s_ep).
        const uint64_t nm2 = dup_f32x2(neg_next_m);
        uint32_t qv[4] = {0u, 0u, 0u, 0u};
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
          if (((w_bm16 >> (4 * q4)) & 0xFu) != 0u) {
            const uint4 vs_u4 = vs4_p[q4];
            const uint64_t e01 = fma_f32x2(raw[4 * q4 + 0], raw[4 * q4 + 1], sq2, nm2);
            const uint64_t e23 = fma_f32x2(raw[4 * q4 + 2], raw[4 * q4 + 3], sq2, nm2);
            const float ep0 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01)));
            const float ep1 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32)));
            const float ep2 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23)));
            const float ep3 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32)));
            const uint32_t b4 = (bm16 >> (4 * q4)) & 0xFu;
            const float p0 = (b4 & 1u) ? ep0 : 0.0f;
            const float p1 = (b4 & 2u) ? ep1 : 0.0f;
            const float p2 = (b4 & 4u) ? ep2 : 0.0f;
            const float p3 = (b4 & 8u) ? ep3 : 0.0f;
            add_f32x2(sum_p2, p0, p1);
            add_f32x2(sum_p2, p2, p3);
            uint32_t u0 = __float_as_uint(p0), u1 = __float_as_uint(p1);
            uint32_t u2 = __float_as_uint(p2), u3 = __float_as_uint(p3);
            mul_f32x2(u0, u1, static_cast<uint64_t>(vs_u4.x) | (static_cast<uint64_t>(vs_u4.y) << 32));
            mul_f32x2(u2, u3, static_cast<uint64_t>(vs_u4.z) | (static_cast<uint64_t>(vs_u4.w) << 32));
            qv[q4] = f4_to_e4m3x4(__uint_as_float(u0), __uint_as_float(u1), __uint_as_float(u2), __uint_as_float(u3));
          }
        }
        if ((qv[0] | qv[1] | qv[2] | qv[3]) != 0u) my_k_mask |= (1u << pair);
        *p_dst = make_uint4(qv[0], qv[1], qv[2], qv[3]);
      } else {
        // Pass 1: packed FFMA2 + ex2 + FADD2 + FMUL2 across active 4-key nibbles (4 iterations, 16 keys).
        const uint64_t nm2 = dup_f32x2(neg_next_m);
        float amax_ps_qtr = 0.0f;
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
          if (((w_bm16 >> (4 * q4)) & 0xFu) != 0u) {
            const uint4 vs_u4 = vs4_p[q4];
            const uint64_t e01 = fma_f32x2(raw[4 * q4 + 0], raw[4 * q4 + 1], sq2, nm2);
            const uint64_t e23 = fma_f32x2(raw[4 * q4 + 2], raw[4 * q4 + 3], sq2, nm2);
            const float ep0 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01)));
            const float ep1 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e01 >> 32)));
            const float ep2 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23)));
            const float ep3 = ex2_approx(__uint_as_float(static_cast<uint32_t>(e23 >> 32)));
            const uint32_t b4 = (bm16 >> (4 * q4)) & 0xFu;
            const float p0 = (b4 & 1u) ? ep0 : 0.0f;
            const float p1 = (b4 & 2u) ? ep1 : 0.0f;
            const float p2 = (b4 & 4u) ? ep2 : 0.0f;
            const float p3 = (b4 & 8u) ? ep3 : 0.0f;
            add_f32x2(sum_p2, p0, p1);
            add_f32x2(sum_p2, p2, p3);
            uint32_t u0 = __float_as_uint(p0), u1 = __float_as_uint(p1);
            uint32_t u2 = __float_as_uint(p2), u3 = __float_as_uint(p3);
            mul_f32x2(u0, u1, static_cast<uint64_t>(vs_u4.x) | (static_cast<uint64_t>(vs_u4.y) << 32));
            mul_f32x2(u2, u3, static_cast<uint64_t>(vs_u4.z) | (static_cast<uint64_t>(vs_u4.w) << 32));
            raw[4 * q4 + 0] = u0;
            raw[4 * q4 + 1] = u1;
            raw[4 * q4 + 2] = u2;
            raw[4 * q4 + 3] = u3;
            amax_ps_qtr = fmaxf(amax_ps_qtr, fmaxf(fmaxf(__uint_as_float(u0), __uint_as_float(u1)),
                                                   fmaxf(__uint_as_float(u2), __uint_as_float(u3))));
          }
        }

        // Exact block-32 amax across (wg=2*pair, wg=2*pair+1): skips 2-warp barrier completely if peer is empty!
        float amax_ps = amax_ps_qtr;
        bool write_ep = true;
        if (w_bm16_peer != 0u) {
          float* const s_amax_cur = s_amax_all + sb * 512;
          s_amax_cur[wg * 128 + m_row] = amax_ps_qtr;
          bar_sync_pair2(pair, q);
          amax_ps = fmaxf(s_amax_cur[(pair * 2 + 0) * 128 + m_row], s_amax_cur[(pair * 2 + 1) * 128 + m_row]);
          write_ep = (half_in_pair == 0);
        }

        // Pass 2: warp-uniform all-zero fast skip + packed FMUL2 & E4M3 quant -> single 16B STS.128.
        if (!__any_sync(FULL, amax_ps > 0.0f)) {
          *p_dst = make_uint4(0u, 0u, 0u, 0u);
          if (write_ep && ep_writer) s_ep_cur[ep_idx] = 0x7f7f7f7fu;
        } else {
          const uint32_t am_bits = __float_as_uint(__fmul_rn(amax_ps, 1.0f / 448.0f));
          const uint32_t ep_clamped = min(max((am_bits + 0x007FFFFFu) >> 23, 1u), 254u);
          const uint32_t e_p = (amax_ps > 0.0f) ? ep_clamped : 127u;
          const float inv_s = (e_p <= 253u) ? __uint_as_float((254u - e_p) << 23) : __uint_as_float(0x00400000u);

          if (write_ep) {
            uint32_t ep4 = e_p;
            ep4 |= (__shfl_down_sync(FULL, ep4, 1) << 8);
            ep4 |= (__shfl_down_sync(FULL, ep4, 2) << 16);
            if (ep_writer) s_ep_cur[ep_idx] = ep4;
          }

          const uint64_t inv_s2 = dup_f32x2(inv_s);
          uint32_t qv[4];
#pragma unroll
          for (int g = 0; g < 4; ++g) {
            if (((w_bm16 >> (4 * g)) & 0xFu) == 0u) {
              qv[g] = 0u;
            } else {
              uint32_t r0v = raw[4 * g + 0], r1v = raw[4 * g + 1];
              uint32_t r2v = raw[4 * g + 2], r3v = raw[4 * g + 3];
              mul_f32x2(r0v, r1v, inv_s2);
              mul_f32x2(r2v, r3v, inv_s2);
              qv[g] = f4_to_e4m3x4(__uint_as_float(r0v), __uint_as_float(r1v), __uint_as_float(r2v),
                                   __uint_as_float(r3v));
            }
          }
          if ((qv[0] | qv[1] | qv[2] | qv[3]) != 0u) my_k_mask |= (1u << pair);
          *p_dst = make_uint4(qv[0], qv[1], qv[2], qv[3]);
        }
      }

      const float sum_p = __fadd_rn(__uint_as_float(static_cast<uint32_t>(sum_p2)),
                                    __uint_as_float(static_cast<uint32_t>(sum_p2 >> 32)));
      l_run_qtr = __fmaf_rn(l_run_qtr, alpha, sum_p);
      m_run = next_m;
      bm32_cur = bm32_nxt;

      const uint32_t warp_k_mask = __reduce_or_sync(FULL, my_k_mask);
      if (lane == 0) s_p_k_mask[sb * 16 + warp] = warp_k_mask;

      if (step > 0 && __any_sync(FULL, need_rescale)) {
        const int pb = (step - 1) & 1;
        bar_wait(b_or + 8 * pb, ((step - 1) >> 1) & 1);
        tc_after();
        rescale_tmem_o_qtr(tO_qtr, need_rescale ? alpha : 1.0f);
        tc_before();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_pf + 8 * sb);
    }

    {
      const int lb = (n_steps - 1) & 1;
      bar_wait(b_or + 8 * lb, ((n_steps - 1) >> 1) & 1);
      tc_after();
      float* const s_l_ex = s_mmax_all + (n_steps & 1) * 512;
      s_l_ex[wg * 128 + m_row] = l_run_qtr;
      bar_sync_q4(q);
      const float l_run = __fadd_rn(__fadd_rn(s_l_ex[m_row], s_l_ex[128 + m_row]),
                                    __fadd_rn(s_l_ex[256 + m_row], s_l_ex[384 + m_row]));
      if constexpr (SPLIT_OUT) {
        const int ep_bid = static_cast<int>(blockIdx.x);
        if (ep_bid >= sp.n_full) {
          epilogue_split_coalesced_hv(sm_f, wg, q, lane, tO_qtr, m_run, l_run, sp, ep_bid - sp.n_full);
        } else {
          const int ep_hk = ep_bid / sp.g_groups;
          const int ep_r0 = ((sp.g_groups - 1) - (ep_bid - ep_hk * sp.g_groups)) * GR;
          epilogue_hv_coalesced<EPIQ_MXF8>(sm_f, wg, q, lane, tO_qtr, l_run, OUT, X_Q, X_SF, row_off, ep_r0, rows, H,
                                           ep_hk, GATE_P, gate_pw);
        }
      } else {
        epilogue_hv_coalesced<EPIQ_MXF8>(sm_f, wg, q, lane, tO_qtr, l_run, OUT, X_Q, X_SF, row_off, r0, rows, H, hk,
                                         GATE_P, gate_pw);
      }
    }
  } else if (warp < 20) {
    // 4 FP8 loader warps: fetch K_FP8 (KS_M3=4), V_FP8 (VS_M3=4), and L1-cached K_SC*(SCALE*LOG2E) + V_SC via
    // bank-conflict-free 32-lane STS.32 (eliminates cp16 .cg L1-bypass + 538K excess SMEM wavefronts + 314K global sectors!).
    const int lw = warp - 16;
    const int kpair = lane >> 4;
    const int kc = (lane >> 3) & 1;
    const int col8 = lane & 7;
    const size_t hk_tok_base = static_cast<size_t>(hk) * hk_stride_toks;
    const unsigned char* const kbase = K_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const unsigned char* const vbase = V_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const float* const ks_base = K_SC + hk_tok_base;
    const float* const vs_base = V_SC + hk_tok_base;
    const float scale_log2e = __fmul_rn(SCALE, 1.4426950408889634f);

    auto load_blk4 = [&](int tile_idx) -> int4 {
      return __ldg(reinterpret_cast<const int4*>(pt + tile_idx * 16 + lw * 4));
    };

    auto issue_kv_fp8 = [&](const unsigned char* src_base, uint32_t dst_stage, int tile_idx, int4 b4, bool load_sc,
                            int step_idx) {
      const uint32_t dst_base = dst_stage + kc * 8192;
      const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
      const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
      const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
      const int sc_off = (step_idx & (SC_RING - 1)) * BT;
      if (tile_full) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), src_base + (static_cast<size_t>(kid) << 8));
          }
        }
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  src_base + (static_cast<size_t>(ok ? kid : 0) << 8), ok);
          }
        }
      }
      if constexpr (NOBAR_V16) {
        cp_commit();
      }
      if (load_sc) {
        if constexpr (NOBAR_V16 && FAST_PV) {
          // V16-P3b: Zero-barrier 4-warp scale ownership (KILLS bar.sync 13, 128 on every KV tile!).
          // lw = 0,2 own K_SC for 32-key blocks blk=0,1; lw = 1,3 own V_SC + 5-step warp-shuffle vmax_blk for blk=0,1.
          // 100% bit-identical S_KS_M3, S_VS_M3, and s_ev_fast; all 4 loader warps still synchronize via b_kf(count=4).
          const int blk_half = lw >> 1;
          const bool is_v_warp = (lw & 1) != 0;
          const int my_blk = __ldg(pt + tile_idx * 16 + blk_half * 8 + (lane >> 2));
          const int n = blk_half * 32 + lane;
          const int kid = my_blk * 4 + (lane & 3);
          const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
          if (!is_v_warp) {
            const float raw_k = ok ? __ldg(ks_base + kid) : 0.0f;
            reinterpret_cast<float*>(sm_f + S_KS_M3)[sc_off + n] = __fmul_rn(raw_k, scale_log2e);
          } else {
            const float raw_v = ok ? __ldg(vs_base + kid) : 0.0f;
            float vmax_blk = raw_v;
            vmax_blk = fmaxf(vmax_blk, __shfl_xor_sync(FULL, vmax_blk, 16));
            vmax_blk = fmaxf(vmax_blk, __shfl_xor_sync(FULL, vmax_blk, 8));
            vmax_blk = fmaxf(vmax_blk, __shfl_xor_sync(FULL, vmax_blk, 4));
            vmax_blk = fmaxf(vmax_blk, __shfl_xor_sync(FULL, vmax_blk, 2));
            vmax_blk = fmaxf(vmax_blk, __shfl_xor_sync(FULL, vmax_blk, 1));
            uint32_t e_sf = 127u;
            float inv_v = 0.0f;
            if (vmax_blk > 0.0f) {
              const int e_ceil = static_cast<int>((__float_as_uint(vmax_blk) + 0x007FFFFFu) >> 23);
              e_sf = static_cast<uint32_t>(min(max(e_ceil - 5, 1), 253));
              inv_v = __uint_as_float((254u - e_sf) << 23);
            }
            reinterpret_cast<float*>(sm_f + S_VS_M3)[sc_off + n] = __fmul_rn(raw_v, inv_v);
            if (lane == 0) s_ev_fast[(step_idx & (SC_RING - 1)) * 2 + blk_half] = static_cast<uint8_t>(e_sf);
          }
        } else {
          const int is_vsc = lane >> 4;
          const int in16 = lane & 15;
          const int b_idx = in16 >> 2;
          const int j = in16 & 3;
          const int my_blk = (b_idx == 0) ? b4.x : (b_idx == 1) ? b4.y : (b_idx == 2) ? b4.z : b4.w;
          const int n = lw * 16 + in16;
          const int kid = my_blk * 4 + j;
          const bool ok = tile_full || ((tile_idx * BT + n < seqk) && (kid < cap));
          const float* const sc_src = is_vsc ? vs_base : ks_base;
          const float raw_sc = ok ? __ldg(sc_src + kid) : 0.0f;
          if constexpr (FAST_PV) {
            if (!is_vsc) {
              reinterpret_cast<float*>(sm_f + S_KS_M3)[sc_off + n] = __fmul_rn(raw_sc, scale_log2e);
            }
            float vm = is_vsc ? raw_sc : 0.0f;
            vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 8));
            vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 4));
            vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 2));
            vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 1));
            const int sc_slot = step_idx & (SC_RING - 1);
            if (lane == 16) s_vmax4_fast[sc_slot * 4 + lw] = vm;
            asm volatile("bar.sync 13, 128;\n" ::: "memory");
            const int blk = lw >> 1;
            const float vmax_blk = fmaxf(s_vmax4_fast[sc_slot * 4 + blk * 2 + 0], s_vmax4_fast[sc_slot * 4 + blk * 2 + 1]);
            uint32_t e_sf = 127u;
            float inv_v = 0.0f;
            if (vmax_blk > 0.0f) {
              const int e_ceil = static_cast<int>((__float_as_uint(vmax_blk) + 0x007FFFFFu) >> 23);
              e_sf = static_cast<uint32_t>(min(max(e_ceil - 5, 1), 253));
              inv_v = __uint_as_float((254u - e_sf) << 23);
            }
            if (is_vsc) {
              reinterpret_cast<float*>(sm_f + S_VS_M3)[sc_off + n] = __fmul_rn(raw_sc, inv_v);
              if (lane == 16 && (lw & 1) == 0) s_ev_fast[sc_slot * 2 + blk] = static_cast<uint8_t>(e_sf);
            }
          } else {
            const uint32_t sc_smem = is_vsc ? S_VS_M3 : S_KS_M3;
            reinterpret_cast<float*>(sm_f + sc_smem)[sc_off + n] = is_vsc ? raw_sc : __fmul_rn(raw_sc, scale_log2e);
          }
        }
      }
      if constexpr (!NOBAR_V16) {
        cp_commit();
      }
    };

    const int4 b_cur = load_blk4(t_beg);
    issue_kv_fp8(kbase, base + S_K_M3, t_beg, b_cur, true, 0);
    issue_kv_fp8(vbase, base + S_V_M3, t_beg, b_cur, false, 0);
    int4 b_nxt = (n_steps > 1) ? load_blk4(t_beg + 1) : make_int4(0, 0, 0, 0);
    if (n_steps > 1) {
      issue_kv_fp8(kbase, base + S_K_M3 + K_STG_FP8, t_beg + 1, b_nxt, true, 1);
    }

    int kv_slot = 0;
    int nv_slot = 1, nv_wait_par = 1;
    int nk_slot = 2, nk_wait_par = 1;
    for (int step = 0; step < n_steps; ++step) {
      const int4 b_after = (step + 2 < n_steps) ? load_blk4(t_beg + step + 2) : make_int4(0, 0, 0, 0);
      if (step + 1 < n_steps) {
        cp_wait2();
      } else {
        cp_wait1();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_kf + 8 * kv_slot);

      if (step + 1 < n_steps) {
        const int ns = step + 1;
        bar_wait(b_ve + 8 * nv_slot, nv_wait_par);
        issue_kv_fp8(vbase, base + S_V_M3 + nv_slot * V_STG_FP8, t_beg + ns, b_nxt, false, ns);
        cp_wait2();
      } else {
        cp_wait0();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_vf + 8 * kv_slot);

      if (step + 2 < n_steps) {
        const int ns2 = step + 2;
        b_nxt = b_after;
        bar_wait(b_ke + 8 * nk_slot, nk_wait_par);
        issue_kv_fp8(kbase, base + S_K_M3 + nk_slot * K_STG_FP8, t_beg + ns2, b_nxt, true, ns2);
      }

      if (++kv_slot == KS_M3) kv_slot = 0;
      if (++nv_slot == VS_M3) { nv_slot = 0; nv_wait_par ^= 1; }
      if (++nk_slot == KS_M3) { nk_slot = 0; nk_wait_par ^= 1; }
    }
  } else {
    // MMA warp (warp 20): copy static SFB_ONES (8 cols for N=256) ONCE; 516 TF FP8 QK + 516 TF MXFP8 block-32 PV!
    const uint32_t id_qk = idesc_fp8(BT, 0);
    const uint32_t id_pv0 = idesc_mxf8(256, 0, 1);
    const uint32_t id_pv1 = idesc_mxf8(256, 1, 1);
    const uint32_t tsfb = tm + T_SFB_ONES;
    const uint64_t sfb_desc = sdesc_sf(base + S_SFB_M3);
    cp_sf_e(tsfb + 0, sfb_desc);
    cp_sf_e(tsfb + 4, sfb_desc);

    const int ep_k8 = lane >> 2;
    const int ep_sh = (lane & 3) << 3;
    bool o_initialized = false;
    int pv_slot = 0, pv_par = 0;
    auto run_pv_step = [&](int pstep) {
      const int pb = pstep & 1;
      bar_wait(b_pf + 8 * pb, (pstep >> 1) & 1);
      bar_wait(b_vf + 8 * pv_slot, pv_par);
      uint32_t km = 0u;
#pragma unroll
      for (int w = 0; w < 16; ++w) km |= s_p_k_mask[pb * 16 + w];
      if (km != 0u) {
        if constexpr (FAST_PV) {
          // V15-P3b: 1-instruction uniform UE8M0 SFA broadcast from loader-normalized per-32-key-half s_ev_fast!
          const int sc_slot = pstep & (SC_RING - 1);
          const uint32_t e0 = s_ev_fast[sc_slot * 2 + 0];
          const uint32_t e1 = s_ev_fast[sc_slot * 2 + 1];
          const uint32_t w_uni = 0x7f7f0000u | (e1 << 8) | e0;
          *reinterpret_cast<uint4*>(sm_f + S_SFA_M3 + pb * SF_ATOM_B + lane * 16) =
              make_uint4(w_uni, w_uni, w_uni, w_uni);
        } else {
          // Bank-conflict-free transpose of packed s_ep[pb][64] -> 512B SFA atom (8 broadcast LDS.32 + 1 coalesced STS.128).
          const uint32_t* const s_ep_pb = s_ep_all + pb * 64;
          uint32_t w_out[4];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const uint32_t e0 = (s_ep_pb[q * 8 + ep_k8] >> ep_sh) & 0xFFu;
            const uint32_t e1 = (s_ep_pb[32 + q * 8 + ep_k8] >> ep_sh) & 0xFFu;
            w_out[q] = 0x7f7f0000u | (e1 << 8) | e0;
          }
          *reinterpret_cast<uint4*>(sm_f + S_SFA_M3 + pb * SF_ATOM_B + lane * 16) =
              make_uint4(w_out[0], w_out[1], w_out[2], w_out[3]);
        }
        proxy_fence();
        __syncwarp();
        tc_after();
        const uint32_t p_addr = base + S_P_M3 + pb * P_BUF_FP8;
        const uint32_t v_addr = base + S_V_M3 + pv_slot * V_STG_FP8;
        const uint32_t tsfa = tm + (pb ? T_SFA1 : T_SFA0);
        cp_sf_e(tsfa, sdesc_sf(base + S_SFA_M3 + pb * SF_ATOM_B));
        if (km & 1u) {
          mma_mxf8_s(tm + T_O, sdesc64_km(p_addr + 0),
                     sdesc128_mn(v_addr + 0, 8192u, 1024u), id_pv0, tsfa, tsfb, o_initialized ? 1u : 0u);
          o_initialized = true;
        }
        if (km & 2u) {
          mma_mxf8_s(tm + T_O, sdesc64_km(p_addr + 32),
                     sdesc128_mn(v_addr + 4096, 8192u, 1024u), id_pv1, tsfa, tsfb, o_initialized ? 1u : 0u);
          o_initialized = true;
        }
        commit_e(b_ve + 8 * pv_slot);
        commit_e(b_or + 8 * pb);
      } else {
        if (lane == 0) bar_arrive(b_ve + 8 * pv_slot);
        if (o_initialized) {
          commit_e(b_or + 8 * pb);
        } else {
          if (lane == 0) bar_arrive(b_or + 8 * pb);
        }
      }
      if (++pv_slot == VS_M3) { pv_slot = 0; pv_par ^= 1; }
    };

    bar_wait(b_qr, 0);
    tc_after();
    int k_slot = 0, k_par = 0;
    for (int step = 0; step < n_steps; ++step) {
      const int sb = step & 1;
      bar_wait(b_se + 8 * sb, ((step >> 1) & 1) ^ 1);
      bar_wait(b_kf + 8 * k_slot, k_par);
      tc_after();
      const uint32_t tS = tm + (sb ? T_S1 : T_S0);
      const uint32_t ks_addr = base + S_K_M3 + k_slot * K_STG_FP8;
#pragma unroll
      for (int k = 0; k < HD / 32; ++k) {
        mma_f8_t(tS, tm + T_Q + 8 * k, sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * k_slot);
      commit_e(b_sf + 8 * sb);
      if (++k_slot == KS_M3) { k_slot = 0; k_par ^= 1; }
      if (step > 0) run_pv_step(step - 1);
    }
    run_pv_step(n_steps - 1);
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 20) tm_dealloc(tm, 512);
#else
  __trap();
#endif
}

// V15-P3a: 8-row union-paged GR=8 (64 queries/CTA) 2-CTA/SM tcgen05 forward attention (`TF_THOR_V15_DSA_GR8=1`):
// - Cuts 30K union bloat ~2.39x -> ~1.55x while keeping 100% identical 2,048 top-k blocks per query.
// - 100% standard M=128 Layout D (full 516 TF): Q[0..63] duplicated in 32 KiB SMEM for Q@K^T -> single-buffered T_S,
//   and transposed PV (O_lo^T [128,64] += V_lo^T @ P^T, O_hi^T [128,64] += V_hi^T @ P^T, a_major=1, b_major=0).
// - SMEM = 114,160 B (111.5 KiB), TMEM = 256 cols, 288T (__launch_bounds__(288, 2)) -> guaranteed 2 CTAs/SM!
// - Incorporates V15-P3b single-pass fast HV-FP8 softmax (loader per-32-key-half V_SC normalization + uniform SFA).
template <bool SPLIT_OUT, bool EPIQ_MXF8 = false>
__device__ __forceinline__ void fwd_impl_mxf8_hv_gr8(const __nv_bfloat16* __restrict__ Q,
                                                     const unsigned char* __restrict__ Q_FP8,
                                                     const float* __restrict__ Q_SC,
                                                     const unsigned char* __restrict__ K_FP8,
                                                     const unsigned char* __restrict__ V_FP8,
                                                     const float* __restrict__ K_SC,
                                                     const float* __restrict__ V_SC,
                                                     const int* __restrict__ PT, const int* __restrict__ SEQK,
                                                     const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT,
                                                     int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                                     SplitSpec sp = {},
                                                     const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0,
                                                     uint8_t* __restrict__ X_Q = nullptr,
                                                     uint8_t* __restrict__ X_SF = nullptr, int row_off = 0) {
#if TF_TA_TC
  extern __shared__ __align__(1024) unsigned char sm_f[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

  int grp, hk;
  bool is_split = false;
  int slice_idx = 0, sub = 0, split_s = 1;
  if constexpr (SPLIT_OUT) {
    const int bid = static_cast<int>(blockIdx.x);
    if (bid < sp.n_full) {
      hk = bid / sp.g_groups;
      grp = (sp.g_groups - 1) - (bid - hk * sp.g_groups);
    } else {
      is_split = true;
      slice_idx = bid - sp.n_full;
      split_s = sp.split_s;
      const int slot = slice_idx / split_s;
      sub = slice_idx - slot * split_s;
      const int task = sp.n_full + slot;
      hk = task / sp.g_groups;
      grp = (sp.g_groups - 1) - (task - hk * sp.g_groups);
    }
  } else {
    grp = (static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x);
    hk = static_cast<int>(blockIdx.y);
  }

  const int seqk = SEQK[grp];
  const int ntiles = (seqk + BT - 1) / BT;
  const int t_beg = is_split ? ((ntiles * sub) / split_s) : 0;
  const int t_end = is_split ? ((ntiles * (sub + 1)) / split_s) : ntiles;
  const int n_steps = t_end - t_beg;
  if (n_steps <= 0) {
    if constexpr (SPLIT_OUT) {
      if (is_split && warp < 2) {
        sp.pm[static_cast<size_t>(slice_idx) * 64 + tid] = -INFINITY;
        sp.pl[static_cast<size_t>(slice_idx) * 64 + tid] = 0.0f;
      }
    }
    return;
  }

  const uint32_t base = su32(sm_f);
  const uint32_t b_qr = base + S_BAR_GR8;
  const uint32_t b_kf = b_qr + 8;
  const uint32_t b_ke = b_kf + 8 * KS_GR8;
  const uint32_t b_vf = b_ke + 8 * KS_GR8;
  const uint32_t b_ve = b_vf + 8 * VS_GR8;
  const uint32_t b_sf = b_ve + 8 * VS_GR8;
  const uint32_t b_se = b_sf + 8;
  const uint32_t b_pf = b_se + 8;
  const uint32_t b_or = b_pf + 16;
  uint32_t* const slot_p = reinterpret_cast<uint32_t*>(sm_f + S_BAR_GR8 + NBAR_GR8 * 8);
  float* const s_vmax4 = reinterpret_cast<float*>(sm_f + S_VMAX_GR8);
  uint8_t* const s_ev = reinterpret_cast<uint8_t*>(sm_f + S_EV_GR8);
  float* const s_mmax_all = reinterpret_cast<float*>(sm_f + S_EX_GR8);
  uint32_t* const s_rm_all = reinterpret_cast<uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B);
  uint32_t* const s_o_live = s_rm_all + 4;
  uint32_t* const s_p_k_mask =
      reinterpret_cast<uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + S_GR8_RM_B);

  // Initialize both SFA atoms (1,024 B) + static SFB_ONES atom (512 B) to 127u (UE8M0 = 1.0) once.
  if (tid < 96) {
    reinterpret_cast<uint4*>(sm_f + S_SFA_GR8)[tid] = make_uint4(0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu, 0x7f7f7f7fu);
  }
  if (tid == 0) {
    bar_init(b_qr, 4);
    for (int i = 0; i < KS_GR8; ++i) { bar_init(b_kf + 8 * i, 4); bar_init(b_ke + 8 * i, 1); }
    for (int i = 0; i < VS_GR8; ++i) { bar_init(b_vf + 8 * i, 4); bar_init(b_ve + 8 * i, 1); }
    bar_init(b_sf, 1);
    bar_init(b_se, 4);
    for (int i = 0; i < 2; ++i) {
      bar_init(b_pf + 8 * i, 4);
      bar_init(b_or + 8 * i, 1);
    }
    *s_o_live = 0u;
    s_o_live[1] = static_cast<uint32_t>(n_steps);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  if (warp == 8) tm_alloc(su32(slot_p), 256);
  proxy_fence();
  tc_before();
  __syncthreads();
  tc_after();
  const uint32_t tm = *slot_p;

  const int r0 = grp * GR8;
  const int* const pt = PT + static_cast<long long>(grp) * UMAX_GR8;
  constexpr unsigned FULL = 0xffffffffu;

  if (warp < 4) {
    // Load Q[0..63] into duplicated 32 KiB SMEM S_Q_GR8 (two 128x128 SW128 chunks: rows 0..63 & 64..127 identical).
    float sQ = 0.0f;
    {
      const int half_k = tid >> 6;
      const int q_half = (tid >> 5) & 1;
      const int m_q = tid & 63;
      const int row_j = m_q >> 3, head_i = m_q & 7, r = r0 + row_j;
      const bool valid = r < rows;
      const long long qh_idx = static_cast<long long>(r) * H + hk * G + head_i;
      unsigned char* const q_chunk = sm_f + S_Q_GR8 + half_k * 16384;
      if (Q_FP8 != nullptr && Q_SC != nullptr) {
        if (valid) sQ = __ldg(Q_SC + qh_idx);
        const int col8 = lane & 7;
        const int sub_r = lane >> 3;
#pragma unroll
        for (int rb = 0; rb < 8; ++rb) {
          const int rm = q_half * 32 + rb * 4 + sub_r;
          const int r_ld = r0 + (rm >> 3);
          uint4 v = make_uint4(0u, 0u, 0u, 0u);
          if (r_ld < rows) {
            const long long idx_ld = static_cast<long long>(r_ld) * H + hk * G + (rm & 7);
            v = ld_cs_v4(Q_FP8 + idx_ld * HD + half_k * 128 + col8 * 16);
          }
          const int sw_off = (col8 ^ (rm & 7)) << 4;
          *reinterpret_cast<uint4*>(q_chunk + rm * 128 + sw_off) = v;
          *reinterpret_cast<uint4*>(q_chunk + (rm + 64) * 128 + sw_off) = v;
        }
      } else {
        const __nv_bfloat16* qp = valid ? (Q + qh_idx * HD + half_k * 128) : nullptr;
        float am_half = 0.0f;
        if (valid) {
          uint32_t m_bf2 = 0u;
#pragma unroll
          for (int g8 = 0; g8 < 16; ++g8) {
            const uint4 w = __ldg(reinterpret_cast<const uint4*>(qp + g8 * 8));
            const uint32_t m01 = bf16x2_absmax(w.x, w.y);
            const uint32_t m23 = bf16x2_absmax(w.z, w.w);
            m_bf2 = bf16x2_absmax(m_bf2, bf16x2_absmax(m01, m23));
          }
          am_half = fmaxf(__uint_as_float(m_bf2 << 16), __uint_as_float(m_bf2 & 0xFFFF0000u));
        }
        s_mmax_all[tid] = am_half;
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        const float am_q = fmaxf(s_mmax_all[m_q], s_mmax_all[64 + m_q]);
        const bool nz_q = (am_q > 1e-30f);
        sQ = nz_q ? __fmul_rn(am_q, 1.0f / 448.0f) : 0.0f;
        const float inv_sq = nz_q ? __fdiv_rn(448.0f, am_q) : 0.0f;
        const int sw_m = m_q & 7;
#pragma unroll
        for (int col8 = 0; col8 < 8; ++col8) {
          uint4 qv = make_uint4(0u, 0u, 0u, 0u);
          if (valid && inv_sq != 0.0f) {
            const uint4 w0 = __ldg(reinterpret_cast<const uint4*>(qp + col8 * 16 + 0));
            const uint4 w1 = __ldg(reinterpret_cast<const uint4*>(qp + col8 * 16 + 8));
            qv.x = f4_to_e4m3x4(__fmul_rn(__uint_as_float(w0.x << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.x & 0xFFFF0000u), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.y << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.y & 0xFFFF0000u), inv_sq));
            qv.y = f4_to_e4m3x4(__fmul_rn(__uint_as_float(w0.z << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.z & 0xFFFF0000u), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.w << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w0.w & 0xFFFF0000u), inv_sq));
            qv.z = f4_to_e4m3x4(__fmul_rn(__uint_as_float(w1.x << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.x & 0xFFFF0000u), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.y << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.y & 0xFFFF0000u), inv_sq));
            qv.w = f4_to_e4m3x4(__fmul_rn(__uint_as_float(w1.z << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.z & 0xFFFF0000u), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.w << 16), inv_sq),
                                 __fmul_rn(__uint_as_float(w1.w & 0xFFFF0000u), inv_sq));
          }
          const int sw_off = (col8 ^ sw_m) << 4;
          *reinterpret_cast<uint4*>(q_chunk + m_q * 128 + sw_off) = qv;
          *reinterpret_cast<uint4*>(q_chunk + (m_q + 64) * 128 + sw_off) = qv;
        }
      }
    }
    proxy_fence();
    __syncwarp();
    if (lane == 0) bar_arrive(b_qr);

    const uint32_t* bits_p = BITS + static_cast<long long>(grp) * GR8 * BW_GR8 + (tid >> 6) * GR8 + ((tid & 63) >> 3) +
                             static_cast<long long>(t_beg) * (2 * GR8);
    float m_run = -INFINITY;
    float l_run_half = 0.0f;

    uint32_t bm32_cur;
    asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(bm32_cur) : "l"(bits_p));

    auto rescale_cols32 = [](uint32_t t_col, const float* s_a32) {
      const uint64_t* const a2 = reinterpret_cast<const uint64_t*>(s_a32);
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t ov[16];
        ld16(t_col + h * 16, ov);
#pragma unroll
        for (int i = 0; i < 8; ++i) mul_f32x2(ov[2 * i], ov[2 * i + 1], a2[h * 8 + i]);
        st16(t_col + h * 16, ov);
      }
    };

    for (int step = 0;; ++step) {
      if (step >= static_cast<int>(*reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + 20))) break;
      const int sb = step & 1;
      const uint32_t bm32 = bm32_cur;
      const int l_tid = threadIdx.x;
      const int l_warp = l_tid >> 5;
      const int l_lane = l_tid & 31;
      const int l_hk = l_warp >> 1;
      const int l_mq = l_tid & 63;

      bar_wait(su32(sm_f) + S_BAR_GR8 + 8 * (1 + 2 * KS_GR8 + 2 * VS_GR8), sb);
      tc_after();
      const uint32_t w_bm32 = __reduce_or_sync(FULL, bm32);

      // Two-half ld16 TMEM read keeps raw[16] instead of raw[32] -> -16 regs -> guaranteed 0 B spills at 2 CTAs/SM!
      const uint32_t t_s = (*reinterpret_cast<const uint32_t*>(sm_f + S_BAR_GR8 + NBAR_GR8 * 8)) +
                           (static_cast<uint32_t>(32 * l_warp) << 16) + T_S_GR8 + l_hk * 32;
      float tm_max_half = -INFINITY;
      if (w_bm32 != 0u) {
        const uint4* const sk4_p =
            reinterpret_cast<const uint4*>(sm_f + S_KS_GR8) + (step & (SC_RING - 1)) * 16 + l_hk * 8;
#pragma unroll
        for (int blk2 = 0; blk2 < 2; ++blk2) {
          const uint32_t w_bm16 = (w_bm32 >> (16 * blk2)) & 0xFFFFu;
          if (w_bm16 != 0u) {
            uint32_t raw16[16];
            ld16(t_s + 16 * blk2, raw16);
            const uint32_t bm16 = (bm32 >> (16 * blk2)) & 0xFFFFu;
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
              if (((w_bm16 >> (4 * q4)) & 0xFu) != 0u) {
                const uint4 sk_u4 = sk4_p[blk2 * 4 + q4];
                mul_f32x2(raw16[4 * q4 + 0], raw16[4 * q4 + 1],
                          static_cast<uint64_t>(sk_u4.x) | (static_cast<uint64_t>(sk_u4.y) << 32));
                mul_f32x2(raw16[4 * q4 + 2], raw16[4 * q4 + 3],
                          static_cast<uint64_t>(sk_u4.z) | (static_cast<uint64_t>(sk_u4.w) << 32));
                const uint32_t bm_nib = (bm16 >> (4 * q4)) & 0xFu;
                if (bm_nib & 1u) tm_max_half = fmaxf(tm_max_half, __uint_as_float(raw16[4 * q4 + 0]));
                if (bm_nib & 2u) tm_max_half = fmaxf(tm_max_half, __uint_as_float(raw16[4 * q4 + 1]));
                if (bm_nib & 4u) tm_max_half = fmaxf(tm_max_half, __uint_as_float(raw16[4 * q4 + 2]));
                if (bm_nib & 8u) tm_max_half = fmaxf(tm_max_half, __uint_as_float(raw16[4 * q4 + 3]));
              }
            }
          }
        }
      }

      {
        float* const s_mmax_cur = reinterpret_cast<float*>(sm_f + S_EX_GR8) + sb * 128;
        s_mmax_cur[l_tid] = tm_max_half;
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        tm_max_half = fmaxf(s_mmax_cur[l_mq], s_mmax_cur[64 + l_mq]);
      }
      const float tm_max = (tm_max_half == -INFINITY) ? -INFINITY : __fmul_rn(tm_max_half, sQ);

      float next_m = m_run;
      float alpha = 1.0f;
      bool need_rescale = false;
      if (tm_max != -INFINITY) {
        if (m_run == -INFINITY) {
          next_m = tm_max;
          alpha = 0.0f;
          need_rescale = false;
        } else if (__fsub_rn(tm_max, m_run) > LAZY_M_THRESH_FAST) {
          next_m = tm_max;
          alpha = ex2_approx(__fsub_rn(m_run, next_m));
          need_rescale = true;
        }
      }

      if (step >= 2) bar_wait(su32(sm_f) + S_BAR_GR8 + 8 * (5 + 2 * KS_GR8 + 2 * VS_GR8 + sb), ((step - 2) >> 1) & 1);

      if (l_hk == 0) {
        reinterpret_cast<float*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B)[sb * 64 + l_mq] = need_rescale ? alpha : 1.0f;
        const uint32_t rm = __ballot_sync(FULL, need_rescale);
        if (l_lane == 0)
          reinterpret_cast<uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B)[sb * 2 + (l_warp & 1)] = rm;
      }

      l_run_half = __fmul_rn(l_run_half, alpha);
      m_run = next_m;

      const int sw64 = (l_mq >> 1) & 3;
      const int p_off = S_P_GR8 + sb * P_BUF_GR8 + l_mq * 64;
      uint32_t nz_or = 0u;

      if (w_bm32 == 0u) {
        *reinterpret_cast<uint4*>(sm_f + p_off + (((l_hk * 2 + 0) ^ sw64) << 4)) = make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(sm_f + p_off + (((l_hk * 2 + 1) ^ sw64) << 4)) = make_uint4(0u, 0u, 0u, 0u);
      } else {
        const uint4* const sk4_p =
            reinterpret_cast<const uint4*>(sm_f + S_KS_GR8) + (step & (SC_RING - 1)) * 16 + l_hk * 8;
        const float* const vs_f =
            reinterpret_cast<const float*>(sm_f + S_VS_GR8) + (step & (SC_RING - 1)) * 64 + l_hk * 32;
        const float neg_nm = (m_run == -INFINITY) ? 0.0f : -m_run;
#pragma unroll
        for (int blk2 = 0; blk2 < 2; ++blk2) {
          const uint32_t w_bm16 = (w_bm32 >> (16 * blk2)) & 0xFFFFu;
          uint4* const p_dst4 = reinterpret_cast<uint4*>(sm_f + p_off + (((l_hk * 2 + blk2) ^ sw64) << 4));
          if (w_bm16 == 0u) {
            *p_dst4 = make_uint4(0u, 0u, 0u, 0u);
          } else {
            uint32_t raw16[16];
            ld16(t_s + 16 * blk2, raw16);
            const uint32_t bm16 = (bm32 >> (16 * blk2)) & 0xFFFFu;
            uint32_t qv[4] = {0u, 0u, 0u, 0u};
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
              if (((w_bm16 >> (4 * q4)) & 0xFu) != 0u) {
                const int qi = blk2 * 4 + q4;
                const uint4 sk_u4 = sk4_p[qi];
                mul_f32x2(raw16[4 * q4 + 0], raw16[4 * q4 + 1],
                          static_cast<uint64_t>(sk_u4.x) | (static_cast<uint64_t>(sk_u4.y) << 32));
                mul_f32x2(raw16[4 * q4 + 2], raw16[4 * q4 + 3],
                          static_cast<uint64_t>(sk_u4.z) | (static_cast<uint64_t>(sk_u4.w) << 32));
                const uint32_t b4 = (bm16 >> (4 * q4)) & 0xFu;
                const float p0 = (b4 & 1u) ? ex2_approx(__fmaf_rn(__uint_as_float(raw16[4 * q4 + 0]), sQ, neg_nm)) : 0.0f;
                const float p1 = (b4 & 2u) ? ex2_approx(__fmaf_rn(__uint_as_float(raw16[4 * q4 + 1]), sQ, neg_nm)) : 0.0f;
                const float p2 = (b4 & 4u) ? ex2_approx(__fmaf_rn(__uint_as_float(raw16[4 * q4 + 2]), sQ, neg_nm)) : 0.0f;
                const float p3 = (b4 & 8u) ? ex2_approx(__fmaf_rn(__uint_as_float(raw16[4 * q4 + 3]), sQ, neg_nm)) : 0.0f;
                l_run_half = __fadd_rn(l_run_half, __fadd_rn(__fadd_rn(p0, p1), __fadd_rn(p2, p3)));
                qv[q4] = f4_to_e4m3x4(__fmul_rn(p0, vs_f[4 * qi + 0]), __fmul_rn(p1, vs_f[4 * qi + 1]),
                                      __fmul_rn(p2, vs_f[4 * qi + 2]), __fmul_rn(p3, vs_f[4 * qi + 3]));
              }
            }
            nz_or |= (qv[0] | qv[1] | qv[2] | qv[3]);
            *p_dst4 = make_uint4(qv[0], qv[1], qv[2], qv[3]);
          }
        }
      }
      tc_before();
      __syncwarp();
      if (l_lane == 0) bar_arrive(su32(sm_f) + S_BAR_GR8 + 8 * (2 + 2 * KS_GR8 + 2 * VS_GR8));

      if (step + 1 < static_cast<int>(*reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + 20))) {
        bits_p += (2 * GR8);
      }
      asm volatile("ld.global.nc.u32 %0, [%1];\n" : "=r"(bm32_cur) : "l"(bits_p));

      const uint32_t warp_k_mask = __any_sync(FULL, nz_or != 0u) ? (1u << l_hk) : 0u;
      if (l_lane == 0) {
        reinterpret_cast<uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + S_GR8_RM_B)[sb * 4 + l_warp] =
            warp_k_mask;
      }

      if (step > 0) {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
        const uint32_t* const s_rm_cur =
            reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B) + sb * 2;
        const uint32_t rm0 = s_rm_cur[0];
        const uint32_t rm1 = s_rm_cur[1];
        if ((rm0 | rm1) != 0u) {
          const int pb = (step - 1) & 1;
          bar_wait(su32(sm_f) + S_BAR_GR8 + 8 * (5 + 2 * KS_GR8 + 2 * VS_GR8 + pb), ((step - 1) >> 1) & 1);
          if (*reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + 16) != 0u) {
            const uint32_t tm_l = (*reinterpret_cast<const uint32_t*>(sm_f + S_BAR_GR8 + NBAR_GR8 * 8)) +
                                  (static_cast<uint32_t>(32 * l_warp) << 16);
            const float* const s_alpha_cur = reinterpret_cast<const float*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B) + sb * 64;
            tc_after();
            if (rm0 != 0u) {
              rescale_cols32(tm_l + T_O_LO_GR8 + 0, s_alpha_cur + 0);
              rescale_cols32(tm_l + T_O_HI_GR8 + 0, s_alpha_cur + 0);
            }
            if (rm1 != 0u) {
              rescale_cols32(tm_l + T_O_LO_GR8 + 32, s_alpha_cur + 32);
              rescale_cols32(tm_l + T_O_HI_GR8 + 32, s_alpha_cur + 32);
            }
            st_wait();
            tc_before();
          }
        }
      }
      proxy_fence();
      __syncwarp();
      if (l_lane == 0) bar_arrive(su32(sm_f) + S_BAR_GR8 + 8 * (3 + 2 * KS_GR8 + 2 * VS_GR8 + sb));
    }

    // Epilogue: 4-pass zero-conflict SMEM transpose (16 KiB reusing dead S_K + S_V) + exact in-register H_256^T!
    {
      const int e_tid = threadIdx.x;
      const int e_mq = e_tid & 63;
      const uint32_t tm_lane = (*reinterpret_cast<const uint32_t*>(sm_f + S_BAR_GR8 + NBAR_GR8 * 8)) +
                               (static_cast<uint32_t>(32 * (e_tid >> 5)) << 16);
      const int e_nsteps = static_cast<int>(*reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + 20));
      const int lb = (e_nsteps - 1) & 1;
      bar_wait(su32(sm_f) + S_BAR_GR8 + 8 * (5 + 2 * KS_GR8 + 2 * VS_GR8 + lb), ((e_nsteps - 1) >> 1) & 1);
      tc_after();
      reinterpret_cast<float*>(sm_f + S_EX_GR8)[e_tid] = l_run_half;
      asm volatile("bar.sync 1, 128;\n" ::: "memory");
      bool ep_split = false;
      int ep_slice_idx = 0, ep_hk = 0, ep_r0 = 0;
      if constexpr (SPLIT_OUT) {
        const int ep_bid = static_cast<int>(blockIdx.x);
        if (ep_bid >= sp.n_full) {
          ep_split = true;
          ep_slice_idx = ep_bid - sp.n_full;
        } else {
          ep_hk = ep_bid / sp.g_groups;
          ep_r0 = ((sp.g_groups - 1) - (ep_bid - ep_hk * sp.g_groups)) * GR8;
        }
      } else {
        ep_hk = static_cast<int>(blockIdx.y);
        ep_r0 = ((static_cast<int>(gridDim.x) - 1) - static_cast<int>(blockIdx.x)) * GR8;
      }
      if (e_tid < 64) {
        const float* const smm = reinterpret_cast<const float*>(sm_f + S_EX_GR8);
        const float l_q = __fadd_rn(smm[e_mq], smm[64 + e_mq]);
        if constexpr (SPLIT_OUT) {
          if (ep_split) {
            sp.pm[static_cast<size_t>(ep_slice_idx) * 64 + e_mq] = m_run;
            sp.pl[static_cast<size_t>(ep_slice_idx) * 64 + e_mq] = l_q;
          }
        }
        reinterpret_cast<float*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B)[e_mq] =
            (l_q > 0.0f) ? (ep_split ? 0.0625f : __fdiv_rn(0.0625f, l_q)) : 0.0f;
      }
      asm volatile("bar.sync 1, 128;\n" ::: "memory");

      const bool o_live = (*reinterpret_cast<const uint32_t*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B + S_GR8_ALPHA_B + 16) != 0u);
      float* const s_o = reinterpret_cast<float*>(sm_f);
      const float* const s_a_ep = reinterpret_cast<const float*>(sm_f + S_EX_GR8 + S_GR8_MMAX_B);

#pragma unroll 1
      for (int pb = 0; pb < 4; ++pb) {
        bool any_pb = false;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          if (s_a_ep[pb * 16 + j] != 0.0f) any_pb = true;
        }
        if (o_live && any_pb) {
          uint32_t ov[16];
          ld16(tm_lane + T_O_LO_GR8 + pb * 16, ov);
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float sc = s_a_ep[pb * 16 + j];
            s_o[j * 256 + 32 * warp + lane] = (sc != 0.0f) ? __fmul_rn(__uint_as_float(ov[j]), sc) : 0.0f;
          }
          ld16(tm_lane + T_O_HI_GR8 + pb * 16, ov);
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            const float sc = s_a_ep[pb * 16 + j];
            s_o[j * 256 + 128 + 32 * warp + lane] = (sc != 0.0f) ? __fmul_rn(__uint_as_float(ov[j]), sc) : 0.0f;
          }
        } else {
#pragma unroll
          for (int j = 0; j < 16; ++j) {
            s_o[j * 256 + 32 * warp + lane] = 0.0f;
            s_o[j * 256 + 128 + 32 * warp + lane] = 0.0f;
          }
        }
        asm volatile("bar.sync 1, 128;\n" ::: "memory");

#pragma unroll 1
        for (int qi = 0; qi < 4; ++qi) {
          const int q_local = warp * 4 + qi;
          const int mq = pb * 16 + q_local;
          const int r_out = ep_r0 + (mq >> 3);
          const int h_idx = ep_hk * G + (mq & 7);
          if (!ep_split && r_out >= rows) continue;
          float x[8];
#pragma unroll
          for (int e = 0; e < 8; ++e) x[e] = s_o[q_local * 256 + e * 32 + lane];
          fwht8_reg(x);
#pragma unroll
          for (int off = 1; off <= 16; off <<= 1) {
            const bool hi = (lane & off) != 0;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              const float o = __shfl_xor_sync(FULL, x[e], off);
              x[e] = hi ? __fsub_rn(o, x[e]) : __fadd_rn(x[e], o);
            }
          }
          if constexpr (SPLIT_OUT) {
            if (ep_split) {
              float* const po_row = sp.po + (static_cast<size_t>(ep_slice_idx) * 64 + mq) * HD;
#pragma unroll
              for (int e = 0; e < 8; ++e) po_row[e * 32 + lane] = x[e];
              continue;
            }
          }
          const __nv_bfloat16* const gate_row =
              (GATE_P != nullptr) ? (GATE_P + static_cast<long long>(r_out) * gate_pw + h_idx * 2 * HD + HD) : nullptr;
          if constexpr (EPIQ_MXF8) {
            const int K = H * HD;
            const int cp = ((K >> 5) + 3) & ~3;
            const long long rg = static_cast<long long>(row_off) + r_out;
            uint32_t sf0 = 0u, sf1 = 0u;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              float val = __bfloat162float(__float2bfloat16_rn(x[e]));
              if (gate_row != nullptr) val = rbf_gate_fast(val, __bfloat162float(__ldg(gate_row + e * 32 + lane)));
              float am = fabsf(val);
              am = fmaxf(am, __shfl_xor_sync(FULL, am, 16));
              am = fmaxf(am, __shfl_xor_sync(FULL, am, 8));
              am = fmaxf(am, __shfl_xor_sync(FULL, am, 4));
              am = fmaxf(am, __shfl_xor_sync(FULL, am, 2));
              am = fmaxf(am, __shfl_xor_sync(FULL, am, 1));
              uint32_t sc_e;
              float inv_sc;
              rht4_epi::mxfp8_ue8m0_from_amax(am, true, sc_e, inv_sc);
              X_Q[rg * K + h_idx * HD + e * 32 + lane] =
                  static_cast<uint8_t>(rht4_epi::cvt_e4m3_byte(__fmul_rn(val, inv_sc)));
              if (e < 4) {
                sf0 |= (sc_e & 0xFFu) << (8 * e);
              } else {
                sf1 |= (sc_e & 0xFFu) << (8 * (e - 4));
              }
            }
            if (lane == 0) {
              *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + 0, cp)) = sf0;
              *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + 4, cp)) = sf1;
            }
          } else {
            __nv_bfloat16* const out_row = OUT + (static_cast<long long>(r_out) * H + h_idx) * HD;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              float val = __bfloat162float(__float2bfloat16_rn(x[e]));
              if (gate_row != nullptr) val = rbf_gate_fast(val, __bfloat162float(__ldg(gate_row + e * 32 + lane)));
              out_row[e * 32 + lane] = __float2bfloat16_rn(val);
            }
          }
        }
        if (pb < 3) asm volatile("bar.sync 1, 128;\n" ::: "memory");
      }
    }
  } else if (warp < 8) {
    // 4 FP8 loader warps (warps 4..7): KS_GR8=2, VS_GR8=2, per-32-key-half V_SC normalization via bar.sync 13, 128.
    const int lw = warp - 4;
    const int kpair = lane >> 4;
    const int kc = (lane >> 3) & 1;
    const int col8 = lane & 7;
    const size_t hk_tok_base = static_cast<size_t>(hk) * hk_stride_toks;
    const unsigned char* const kbase = K_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const unsigned char* const vbase = V_FP8 + hk_tok_base * HD + kc * 128 + col8 * 16;
    const float* const ks_base = K_SC + hk_tok_base;
    const float* const vs_base = V_SC + hk_tok_base;
    const float scale_log2e = __fmul_rn(SCALE, 1.4426950408889634f);

    auto load_blk4 = [&](int tile_idx) -> int4 {
      return __ldg(reinterpret_cast<const int4*>(pt + tile_idx * 16 + lw * 4));
    };

    auto issue_kv_fp8 = [&](const unsigned char* src_base, uint32_t dst_stage, int tile_idx, int4 b4, bool load_sc,
                            int step_idx) {
      const uint32_t dst_base = dst_stage + kc * 8192;
      const int blk[4] = {b4.x, b4.y, b4.z, b4.w};
      const int max_b = max(max(b4.x, b4.y), max(b4.z, b4.w));
      const bool tile_full = ((tile_idx + 1) * BT <= seqk) && (max_b * 4 + 3 < cap);
      const int sc_off = (step_idx & (SC_RING - 1)) * BT;
      if (tile_full) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            cp16(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4), src_base + (static_cast<size_t>(kid) << 8));
          }
        }
      } else {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
          const int key0 = blk[b] * 4;
#pragma unroll
          for (int j2 = 0; j2 < 2; ++j2) {
            const int j = 2 * j2 + kpair;
            const int n = lw * 16 + b * 4 + j;
            const int kid = key0 + j;
            const bool ok = (tile_idx * BT + n < seqk) && (kid < cap);
            cp16z(dst_base + n * 128 + ((col8 ^ (n & 7)) << 4),
                  src_base + (static_cast<size_t>(ok ? kid : 0) << 8), ok);
          }
        }
      }
      if (load_sc) {
        const int is_vsc = lane >> 4;
        const int in16 = lane & 15;
        const int b_idx = in16 >> 2;
        const int j = in16 & 3;
        const int my_blk = (b_idx == 0) ? b4.x : (b_idx == 1) ? b4.y : (b_idx == 2) ? b4.z : b4.w;
        const int n = lw * 16 + in16;
        const int kid = my_blk * 4 + j;
        const bool ok = tile_full || ((tile_idx * BT + n < seqk) && (kid < cap));
        const float* const sc_src = is_vsc ? vs_base : ks_base;
        const float raw_sc = ok ? __ldg(sc_src + kid) : 0.0f;
        if (!is_vsc) {
          reinterpret_cast<float*>(sm_f + S_KS_GR8)[sc_off + n] = __fmul_rn(raw_sc, scale_log2e);
        }
        float vm = is_vsc ? raw_sc : 0.0f;
        vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 8));
        vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 4));
        vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 2));
        vm = fmaxf(vm, __shfl_xor_sync(FULL, vm, 1));
        const int sc_slot = step_idx & (SC_RING - 1);
        if (lane == 16) s_vmax4[sc_slot * 4 + lw] = vm;
        asm volatile("bar.sync 13, 128;\n" ::: "memory");
        const int blk_half = lw >> 1;
        const float vmax_blk =
            fmaxf(s_vmax4[sc_slot * 4 + blk_half * 2 + 0], s_vmax4[sc_slot * 4 + blk_half * 2 + 1]);
        uint32_t e_sf = 127u;
        float inv_v = 0.0f;
        if (vmax_blk > 0.0f) {
          const int e_ceil = static_cast<int>((__float_as_uint(vmax_blk) + 0x007FFFFFu) >> 23);
          e_sf = static_cast<uint32_t>(min(max(e_ceil - 5, 1), 253));
          inv_v = __uint_as_float((254u - e_sf) << 23);
        }
        if (is_vsc) {
          reinterpret_cast<float*>(sm_f + S_VS_GR8)[sc_off + n] = __fmul_rn(raw_sc, inv_v);
          if (lane == 16 && (lw & 1) == 0) s_ev[sc_slot * 2 + blk_half] = static_cast<uint8_t>(e_sf);
        }
      }
      cp_commit();
    };

    const int4 b_cur = load_blk4(t_beg);
    issue_kv_fp8(kbase, base + S_K_GR8, t_beg, b_cur, true, 0);
    issue_kv_fp8(vbase, base + S_V_GR8, t_beg, b_cur, false, 0);
    int4 b_nxt = (n_steps > 1) ? load_blk4(t_beg + 1) : make_int4(0, 0, 0, 0);
    if (n_steps > 1) {
      issue_kv_fp8(kbase, base + S_K_GR8 + K_STG_FP8, t_beg + 1, b_nxt, true, 1);
    }

    for (int step = 0; step < n_steps; ++step) {
      const int kv_slot = step & 1;
      const int4 b_after = (step + 2 < n_steps) ? load_blk4(t_beg + step + 2) : make_int4(0, 0, 0, 0);
      if (step + 1 < n_steps) {
        cp_wait2();
      } else {
        cp_wait1();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_kf + 8 * kv_slot);

      if (step + 1 < n_steps) {
        const int ns = step + 1;
        const int nv_slot = ns & 1;
        bar_wait(b_ve + 8 * nv_slot, ((ns >> 1) & 1) ^ 1);
        issue_kv_fp8(vbase, base + S_V_GR8 + nv_slot * V_STG_FP8, t_beg + ns, b_nxt, false, ns);
        cp_wait2();
      } else {
        cp_wait0();
      }
      proxy_fence();
      __syncwarp();
      if (lane == 0) bar_arrive(b_vf + 8 * kv_slot);

      if (step + 2 < n_steps) {
        const int ns2 = step + 2;
        const int nk_slot = ns2 & 1;
        b_nxt = b_after;
        bar_wait(b_ke + 8 * nk_slot, ((ns2 >> 1) & 1) ^ 1);
        issue_kv_fp8(kbase, base + S_K_GR8 + nk_slot * K_STG_FP8, t_beg + ns2, b_nxt, true, ns2);
      }
    }
  } else {
    // MMA warp (warp 8): standard M=128 Layout D FP8 QK + transposed MXFP8 PV (O_lo^T & O_hi^T, N=64, a_major=1).
    const uint32_t id_qk = idesc_fp8(BT, 0);
    const uint32_t id_pv0 = idesc_mxf8(64, 0, 0, 1);
    const uint32_t id_pv1 = idesc_mxf8(64, 1, 0, 1);
    const uint32_t tsfb = tm + T_SFB_GR8;
    cp_sf_e(tsfb, sdesc_sf(base + S_SFB_GR8));

    bool o_initialized = false;
    auto run_pv_step = [&](int pstep) {
      const int pb = pstep & 1;
      const int pv_par = (pstep >> 1) & 1;
      bar_wait(b_pf + 8 * pb, pv_par);
      bar_wait(b_vf + 8 * pb, pv_par);
      const uint32_t km = s_p_k_mask[pb * 4 + 0] | s_p_k_mask[pb * 4 + 1] | s_p_k_mask[pb * 4 + 2] |
                          s_p_k_mask[pb * 4 + 3];
      if (km != 0u) {
        const int sc_slot = pstep & (SC_RING - 1);
        const uint32_t e0 = s_ev[sc_slot * 2 + 0];
        const uint32_t e1 = s_ev[sc_slot * 2 + 1];
        const uint32_t w_uni = 0x7f7f0000u | (e1 << 8) | e0;
        *reinterpret_cast<uint4*>(sm_f + S_SFA_GR8 + pb * SF_ATOM_B + lane * 16) =
            make_uint4(w_uni, w_uni, w_uni, w_uni);
        proxy_fence();
        __syncwarp();
        tc_after();
        const uint32_t p_addr = base + S_P_GR8 + pb * P_BUF_GR8;
        const uint32_t v_addr = base + S_V_GR8 + pb * V_STG_FP8;
        const uint32_t tsfa = tm + (pb ? T_SFA1_GR8 : T_SFA0_GR8);
        cp_sf_e(tsfa, sdesc_sf(base + S_SFA_GR8 + pb * SF_ATOM_B));
        if (km & 1u) {
          const uint32_t acc0 = o_initialized ? 1u : 0u;
          mma_mxf8_s(tm + T_O_LO_GR8, sdesc128_mn(v_addr + 0, 8192u, 1024u), sdesc64_km(p_addr + 0), id_pv0, tsfa,
                     tsfb, acc0);
          mma_mxf8_s(tm + T_O_HI_GR8, sdesc128_mn(v_addr + 8192, 8192u, 1024u), sdesc64_km(p_addr + 0), id_pv0, tsfa,
                     tsfb, acc0);
          o_initialized = true;
        }
        if (km & 2u) {
          const uint32_t acc1 = o_initialized ? 1u : 0u;
          mma_mxf8_s(tm + T_O_LO_GR8, sdesc128_mn(v_addr + 4096, 8192u, 1024u), sdesc64_km(p_addr + 32), id_pv1, tsfa,
                     tsfb, acc1);
          mma_mxf8_s(tm + T_O_HI_GR8, sdesc128_mn(v_addr + 12288, 8192u, 1024u), sdesc64_km(p_addr + 32), id_pv1, tsfa,
                     tsfb, acc1);
          o_initialized = true;
        }
        if (lane == 0) *s_o_live = 1u;
        commit_e(b_ve + 8 * pb);
        commit_e(b_or + 8 * pb);
      } else {
        if (lane == 0) bar_arrive(b_ve + 8 * pb);
        if (o_initialized) {
          commit_e(b_or + 8 * pb);
        } else {
          if (lane == 0) bar_arrive(b_or + 8 * pb);
        }
      }
    };

    bar_wait(b_qr, 0);
    tc_after();
    const uint32_t q_addr = base + S_Q_GR8;
    for (int step = 0; step < n_steps; ++step) {
      const int sb = step & 1;
      const int k_par = (step >> 1) & 1;
      bar_wait(b_se, sb ^ 1);
      bar_wait(b_kf + 8 * sb, k_par);
      tc_after();
      const uint32_t ks_addr = base + S_K_GR8 + sb * K_STG_FP8;
#pragma unroll
      for (int k = 0; k < HD / 32; ++k) {
        mma_f8_s(tm + T_S_GR8, sdesc128_km(q_addr + (k >> 2) * 16384 + (k & 3) * 32),
                 sdesc128_km(ks_addr + (k >> 2) * 8192 + (k & 3) * 32), id_qk, k > 0 ? 1u : 0u);
      }
      commit_e(b_ke + 8 * sb);
      commit_e(b_sf);
      if (step > 0) run_pv_step(step - 1);
    }
    run_pv_step(n_steps - 1);
  }

  tc_before();
  __syncthreads();
  tc_after();
  if (warp == 8) tm_dealloc(tm, 256);
#else
  __trap();
#endif
}

// Coalesced exact FP32 log-sum-exp merge for 20-SM Wave-Tail Split-K slices (shared by off, qk, all_pcv, mxf8_hv, gr8)
// with optional fused fn_attn_gate_vec epilogue (GATE_P != nullptr) and direct Block-32 MXFP8 emit (EPIQ_MXF8=true).
// Grid: (rem, 1, 1), Block: 2*GR_N*G (256 for GR=16, 128 for GR=8; 2 threads/query -> 128 dims = 4 MXFP8 blocks/thread).
template <bool EPIQ_MXF8 = false, int GR_N = GR>
__device__ __forceinline__ void split_merge_impl(const float* __restrict__ PO, const float* __restrict__ PM,
                                                 const float* __restrict__ PL, __nv_bfloat16* __restrict__ OUT,
                                                 int rows, int H, int n_full, int g_groups, int split_s,
                                                 const __nv_bfloat16* __restrict__ GATE_P = nullptr, int gate_pw = 0,
                                                 uint8_t* __restrict__ X_Q = nullptr,
                                                 uint8_t* __restrict__ X_SF = nullptr, int row_off = 0) {
#if TF_TA_TC
  constexpr int QM = GR_N * G;
  const int slot = static_cast<int>(blockIdx.x);
  const int m = static_cast<int>(threadIdx.x) >> 1;      // 0..QM-1
  const int half = static_cast<int>(threadIdx.x) & 1;    // 0 (dims 0..127) or 1 (dims 128..255)
  const int task = n_full + slot;
  const int hk = task / g_groups;
  const int grp = (g_groups - 1) - (task - hk * g_groups);
  const int row_j = m >> 3, head_i = m & 7;
  const int r = grp * GR_N + row_j;
  if (r >= rows) return;

  float ms[5], ls[5], ws[5];
  float m_max = -INFINITY;
  const int s_clamped = min(split_s, 5);
  for (int s = 0; s < s_clamped; ++s) {
    const size_t sid = static_cast<size_t>(slot * split_s + s) * QM + m;
    const float mv = PM[sid];
    const float lv = PL[sid];
    ms[s] = mv;
    ls[s] = lv;
    if (lv > 0.0f) m_max = fmaxf(m_max, mv);
  }
  const int h_idx = hk * G + head_i;
  if (m_max == -INFINITY) {
    if constexpr (EPIQ_MXF8) {
      const int K = H * HD;
      const int cp = ((K >> 5) + 3) & ~3;
      const long long rg = static_cast<long long>(row_off) + r;
      uint4* const q_dst = reinterpret_cast<uint4*>(X_Q + rg * K + h_idx * HD + half * 128);
#pragma unroll
      for (int i = 0; i < 8; ++i) q_dst[i] = make_uint4(0u, 0u, 0u, 0u);
      *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + half * 4, cp)) = 0x7f7f7f7fu;
    } else {
      __nv_bfloat16* const out_row = OUT + (static_cast<long long>(r) * H + h_idx) * HD + half * 128;
#pragma unroll
      for (int g8 = 0; g8 < 16; ++g8) st_cs_v4(out_row + g8 * 8, make_uint4(0u, 0u, 0u, 0u));
    }
    return;
  }
  float l_tot = 0.0f;
  for (int s = 0; s < s_clamped; ++s) {
    const float w = (ls[s] > 0.0f && ms[s] != -INFINITY) ? ex2_approx(__fsub_rn(ms[s], m_max)) : 0.0f;
    ws[s] = w;
    l_tot = __fmaf_rn(ls[s], w, l_tot);
  }
  const float inv_l = (l_tot > 0.0f) ? __fdiv_rn(1.0f, l_tot) : 0.0f;
  for (int s = 0; s < s_clamped; ++s) ws[s] = __fmul_rn(ws[s], inv_l);

  const __nv_bfloat16* const gate_row =
      (GATE_P != nullptr) ? (GATE_P + static_cast<long long>(r) * gate_pw + h_idx * 2 * HD + HD + half * 128) : nullptr;
  if constexpr (EPIQ_MXF8) {
    const int K = H * HD;
    const int cp = ((K >> 5) + 3) & ~3;
    const long long rg = static_cast<long long>(row_off) + r;
    auto merge_g4 = [&](int d4) -> uint2 {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
      const int d_off = half * 128 + d4 * 4;
      for (int s = 0; s < s_clamped; ++s) {
        const float w = ws[s];
        if (w == 0.0f) continue;
        const float4 v0 = *reinterpret_cast<const float4*>(
            PO + (static_cast<size_t>(slot * split_s + s) * QM + m) * HD + d_off);
        a0 = __fmaf_rn(v0.x, w, a0); a1 = __fmaf_rn(v0.y, w, a1);
        a2 = __fmaf_rn(v0.z, w, a2); a3 = __fmaf_rn(v0.w, w, a3);
      }
      uint2 out_u2 = make_uint2(pack_bf2(a0, a1), pack_bf2(a2, a3));
      if (gate_row != nullptr) out_u2 = apply_gate_u2(out_u2, gate_row + d4 * 4);
      return out_u2;
    };
    uint32_t sf4 = 0u;
#pragma unroll 1
    for (int b32 = 0; b32 < 4; ++b32) {
      uint4 blk_raw[4];
      const int base_d4 = b32 * 8;
#pragma unroll
      for (int sub = 0; sub < 4; ++sub) {
        const uint2 lo = merge_g4(base_d4 + sub * 2);
        const uint2 hi = merge_g4(base_d4 + sub * 2 + 1);
        blk_raw[sub] = make_uint4(lo.x, lo.y, hi.x, hi.y);
      }
      const uint32_t e = rht4_epi::quant_block32_mxfp8_1thread_bf16x32_emit(blk_raw, rg, h_idx * 8 + half * 4 + b32,
                                                                            X_Q, K);
      sf4 |= (e & 0xFFu) << (8 * b32);
    }
    *reinterpret_cast<uint32_t*>(X_SF + rht4_epi::sf_swizzle_128x4(rg, h_idx * 8 + half * 4, cp)) = sf4;
  } else {
    __nv_bfloat16* const out_row = OUT + (static_cast<long long>(r) * H + h_idx) * HD + half * 128;
    for (int g8 = 0; g8 < 16; ++g8) {
      float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
      const int d_off = half * 128 + g8 * 8;
      for (int s = 0; s < s_clamped; ++s) {
        const float w = ws[s];
        if (w == 0.0f) continue;
        const float* const p = PO + (static_cast<size_t>(slot * split_s + s) * QM + m) * HD + d_off;
        const float4 v0 = *reinterpret_cast<const float4*>(p);
        const float4 v1 = *reinterpret_cast<const float4*>(p + 4);
        a0 = __fmaf_rn(v0.x, w, a0); a1 = __fmaf_rn(v0.y, w, a1);
        a2 = __fmaf_rn(v0.z, w, a2); a3 = __fmaf_rn(v0.w, w, a3);
        a4 = __fmaf_rn(v1.x, w, a4); a5 = __fmaf_rn(v1.y, w, a5);
        a6 = __fmaf_rn(v1.z, w, a6); a7 = __fmaf_rn(v1.w, w, a7);
      }
      uint4 out_u4 = make_uint4(pack_bf2(a0, a1), pack_bf2(a2, a3), pack_bf2(a4, a5), pack_bf2(a6, a7));
      if (gate_row != nullptr) out_u4 = apply_gate_u4(out_u4, gate_row + g8 * 8);
      st_cs_v4(out_row + g8 * 8, out_u4);
    }
  }
#else
  __trap();
#endif
}

}  // namespace thor_attn_d8

extern "C" __global__ void __launch_bounds__(thor_attn_d8::T_UNION)
    tf_thor_union_d8(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                     const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT, int* __restrict__ SEQK,
                     uint32_t* __restrict__ BITS) {
  thor_attn_d8::union_impl(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, BITS, thor_attn_d8::MW);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::T_UNION)
    tf_thor_union_d8_dyn(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                         const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT, int* __restrict__ SEQK,
                         uint32_t* __restrict__ BITS, int dyn_mw) {
  thor_attn_d8::union_impl(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, BITS, dyn_mw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::T_UNION_GR8)
    tf_thor_union_d8_gr8_dyn(const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
                             const int* __restrict__ POS0, int rows, int idw, int* __restrict__ PT,
                             int* __restrict__ SEQK, uint32_t* __restrict__ BITS, int dyn_mw) {
  thor_attn_d8::union_impl<thor_attn_d8::GR8, thor_attn_d8::UMAX_GR8, thor_attn_d8::BW_GR8,
                           thor_attn_d8::T_UNION_GR8>(IDS, NKR, SPR, POS0, rows, idw, PT, SEQK, BITS, dyn_mw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                       const __nv_bfloat16* __restrict__ VC, const int* __restrict__ PT,
                       const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                       __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap) {
  thor_attn_d8::fwd_impl<false, false, false, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_hk(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                          const __nv_bfloat16* __restrict__ VC, const int* __restrict__ PT,
                          const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                          __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                          int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl<false, false, true, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap,
                                                    hk_stride_toks, {}, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_hk_split(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                const __nv_bfloat16* __restrict__ VC, const int* __restrict__ PT,
                                const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl<false, false, true, true>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap,
                                                   hk_stride_toks, {}, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_kv4(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                           const unsigned char* __restrict__ VC, const int* __restrict__ PT,
                           const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                           __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap) {
  thor_attn_d8::fwd_impl<true, false, false, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_kv4_paged(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ KC,
                                 const unsigned char* __restrict__ VC, const int* __restrict__ PT,
                                 const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                 __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                 thor_attn_d8::Pg pg) {
  thor_attn_d8::fwd_impl<true, true, false, false>(Q, KC, VC, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap, 0, pg);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_qk_fp8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                              const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                              const float* __restrict__ K_SC, const __nv_bfloat16* __restrict__ V_BF16,
                              const int* __restrict__ PT, const int* __restrict__ SEQK,
                              const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT, int rows, int H,
                              int HK, float SCALE, int cap, int hk_stride_toks,
                              const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_qk_fp8<false>(Q, Q_FP8, Q_SC, K_FP8, K_SC, V_BF16, PT, SEQK, BITS, OUT, rows, H, HK, SCALE,
                                       cap, hk_stride_toks, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_qk_fp8_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                    const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                    const float* __restrict__ K_SC, const __nv_bfloat16* __restrict__ V_BF16,
                                    const int* __restrict__ PT, const int* __restrict__ SEQK,
                                    const uint32_t* __restrict__ BITS, __nv_bfloat16* __restrict__ OUT, int rows, int H,
                                    int HK, float SCALE, int cap, int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                    const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_qk_fp8<true>(Q, Q_FP8, Q_SC, K_FP8, K_SC, V_BF16, PT, SEQK, BITS, OUT, rows, H, HK, SCALE, cap,
                                      hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_pcv_fp8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                               const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                               const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                               const float* __restrict__ V_PCV_SC, const int* __restrict__ PT,
                               const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                               __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                               int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_pcv_fp8<false>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_PCV_SC, PT, SEQK, BITS, OUT, rows, H, HK,
                                        SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_THREADS, 1)
    tf_thor_attn_tc_d8_pcv_fp8_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                     const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                     const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                     const float* __restrict__ V_PCV_SC, const int* __restrict__ PT,
                                     const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                     __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                     int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                     const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_pcv_fp8<true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_PCV_SC, PT, SEQK, BITS, OUT, rows, H, HK,
                                       SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                               const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                               const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                               const float* __restrict__ V_SC, const int* __restrict__ PT,
                               const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                               __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                               int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT, rows, H, HK,
                                        SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                     const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                     const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                     const float* __restrict__ V_SC, const int* __restrict__ PT,
                                     const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                     __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                     int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                     const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, false>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT, rows, H,
                                              HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_epiq(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                    const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                    const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                    const float* __restrict__ V_SC, const int* __restrict__ PT,
                                    const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                    uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off, int rows,
                                    int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                    const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr, rows,
                                              H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw, X_Q, X_SF,
                                              row_off);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_epiq_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                          const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                          const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                          const float* __restrict__ V_SC, const int* __restrict__ PT,
                                          const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                          uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off, int rows,
                                          int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                          thor_attn_d8::SplitSpec sp, const __nv_bfloat16* __restrict__ GATE_P,
                                          int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr, rows,
                                             H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw, X_Q, X_SF,
                                             row_off);
}

// V15-P3b: Fast HV-FP8 16-row forward variants (`TF_THOR_V15_DSA_FAST_PV=1`: single-pass softmax, 0 bar_sync_pair2).
extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_fast(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                    const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                    const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                    const float* __restrict__ V_SC, const int* __restrict__ PT,
                                    const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                    __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                    int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false, false, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT,
                                                     rows, H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_fast_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                          const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                          const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                          const float* __restrict__ V_SC, const int* __restrict__ PT,
                                          const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                          __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE,
                                          int cap, int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                          const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, false, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT, rows,
                                                    H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_fast_epiq(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                         const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                         const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                         const float* __restrict__ V_SC, const int* __restrict__ PT,
                                         const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                         uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off, int rows,
                                         int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                         const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr,
                                                    rows, H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw, X_Q,
                                                    X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_fast_epiq_split(const __nv_bfloat16* __restrict__ Q,
                                               const unsigned char* __restrict__ Q_FP8,
                                               const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                               const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                               const float* __restrict__ V_SC, const int* __restrict__ PT,
                                               const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                               uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off,
                                               int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                               thor_attn_d8::SplitSpec sp, const __nv_bfloat16* __restrict__ GATE_P,
                                               int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr,
                                                   rows, H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw, X_Q,
                                                   X_SF, row_off);
}

// V15-P3a: GR=8 (8 rows = 64 queries/CTA, 2 CTAs/SM, SMEM=111.5 KiB, TMEM=256 cols) forward variants (`TF_THOR_V15_DSA_GR8=1`).
extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_GR8_THREADS, 2)
    tf_thor_attn_tc_d8_mxf8_hv_gr8(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                   const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                   const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                   const float* __restrict__ V_SC, const int* __restrict__ PT,
                                   const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                   __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                   int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv_gr8<false, false>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT, rows,
                                                   H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_GR8_THREADS, 2)
    tf_thor_attn_tc_d8_mxf8_hv_gr8_split(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                         const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                         const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                         const float* __restrict__ V_SC, const int* __restrict__ PT,
                                         const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                         __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                         int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                         const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv_gr8<true, false>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT, rows,
                                                  H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_GR8_THREADS, 2)
    tf_thor_attn_tc_d8_mxf8_hv_gr8_epiq(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                        const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                        const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                        const float* __restrict__ V_SC, const int* __restrict__ PT,
                                        const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                        uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off, int rows,
                                        int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                        const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv_gr8<false, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr,
                                                  rows, H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P, gate_pw, X_Q,
                                                  X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_GR8_THREADS, 2)
    tf_thor_attn_tc_d8_mxf8_hv_gr8_epiq_split(const __nv_bfloat16* __restrict__ Q,
                                              const unsigned char* __restrict__ Q_FP8, const float* __restrict__ Q_SC,
                                              const unsigned char* __restrict__ K_FP8,
                                              const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                              const float* __restrict__ V_SC, const int* __restrict__ PT,
                                              const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                              uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off,
                                              int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                              thor_attn_d8::SplitSpec sp, const __nv_bfloat16* __restrict__ GATE_P,
                                              int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv_gr8<true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, nullptr,
                                                 rows, H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw, X_Q,
                                                 X_SF, row_off);
}

// V16-P3b: Zero-barrier GR=16 HV-FP8 forward variants (`TF_THOR_V16_DSA_NOBAR=1`: kills bar.sync 13, 128!).
extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_v16_nobar(const __nv_bfloat16* __restrict__ Q, const unsigned char* __restrict__ Q_FP8,
                                         const float* __restrict__ Q_SC, const unsigned char* __restrict__ K_FP8,
                                         const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                         const float* __restrict__ V_SC, const int* __restrict__ PT,
                                         const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                         __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE, int cap,
                                         int hk_stride_toks, const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false, false, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS,
                                                           OUT, rows, H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P,
                                                           gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_split(const __nv_bfloat16* __restrict__ Q,
                                               const unsigned char* __restrict__ Q_FP8, const float* __restrict__ Q_SC,
                                               const unsigned char* __restrict__ K_FP8,
                                               const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                               const float* __restrict__ V_SC, const int* __restrict__ PT,
                                               const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                               __nv_bfloat16* __restrict__ OUT, int rows, int H, int HK, float SCALE,
                                               int cap, int hk_stride_toks, thor_attn_d8::SplitSpec sp,
                                               const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, false, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS, OUT,
                                                          rows, H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_epiq(const __nv_bfloat16* __restrict__ Q,
                                              const unsigned char* __restrict__ Q_FP8, const float* __restrict__ Q_SC,
                                              const unsigned char* __restrict__ K_FP8,
                                              const unsigned char* __restrict__ V_FP8, const float* __restrict__ K_SC,
                                              const float* __restrict__ V_SC, const int* __restrict__ PT,
                                              const int* __restrict__ SEQK, const uint32_t* __restrict__ BITS,
                                              uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF, int row_off,
                                              int rows, int H, int HK, float SCALE, int cap, int hk_stride_toks,
                                              const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<false, true, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS,
                                                          nullptr, rows, H, HK, SCALE, cap, hk_stride_toks, {}, GATE_P,
                                                          gate_pw, X_Q, X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(thor_attn_d8::FWD_M3_THREADS, 1)
    tf_thor_attn_tc_d8_mxf8_hv_v16_nobar_epiq_split(const __nv_bfloat16* __restrict__ Q,
                                                    const unsigned char* __restrict__ Q_FP8,
                                                    const float* __restrict__ Q_SC,
                                                    const unsigned char* __restrict__ K_FP8,
                                                    const unsigned char* __restrict__ V_FP8,
                                                    const float* __restrict__ K_SC, const float* __restrict__ V_SC,
                                                    const int* __restrict__ PT, const int* __restrict__ SEQK,
                                                    const uint32_t* __restrict__ BITS, uint8_t* __restrict__ X_Q,
                                                    uint8_t* __restrict__ X_SF, int row_off, int rows, int H, int HK,
                                                    float SCALE, int cap, int hk_stride_toks,
                                                    thor_attn_d8::SplitSpec sp,
                                                    const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::fwd_impl_mxf8_hv<true, true, true, true>(Q, Q_FP8, Q_SC, K_FP8, V_FP8, K_SC, V_SC, PT, SEQK, BITS,
                                                         nullptr, rows, H, HK, SCALE, cap, hk_stride_toks, sp, GATE_P,
                                                         gate_pw, X_Q, X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_attn_split_merge(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                             __nv_bfloat16* __restrict__ OUT, int rows, int H, int n_full, int g_groups, int split_s,
                             const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::split_merge_impl<false>(PO, PM, PL, OUT, rows, H, n_full, g_groups, split_s, GATE_P, gate_pw);
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_attn_split_merge_mxf8(const float* __restrict__ PO, const float* __restrict__ PM,
                                  const float* __restrict__ PL, uint8_t* __restrict__ X_Q, uint8_t* __restrict__ X_SF,
                                  int row_off, int rows, int H, int n_full, int g_groups, int split_s,
                                  const __nv_bfloat16* __restrict__ GATE_P, int gate_pw) {
  thor_attn_d8::split_merge_impl<true>(PO, PM, PL, nullptr, rows, H, n_full, g_groups, split_s, GATE_P, gate_pw, X_Q,
                                       X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_attn_split_merge_gr8(const float* __restrict__ PO, const float* __restrict__ PM,
                                 const float* __restrict__ PL, __nv_bfloat16* __restrict__ OUT, int rows, int H,
                                 int n_full, int g_groups, int split_s, const __nv_bfloat16* __restrict__ GATE_P,
                                 int gate_pw) {
  thor_attn_d8::split_merge_impl<false, thor_attn_d8::GR8>(PO, PM, PL, OUT, rows, H, n_full, g_groups, split_s, GATE_P,
                                                           gate_pw);
}

extern "C" __global__ void __launch_bounds__(128)
    tf_thor_attn_split_merge_gr8_mxf8(const float* __restrict__ PO, const float* __restrict__ PM,
                                      const float* __restrict__ PL, uint8_t* __restrict__ X_Q,
                                      uint8_t* __restrict__ X_SF, int row_off, int rows, int H, int n_full,
                                      int g_groups, int split_s, const __nv_bfloat16* __restrict__ GATE_P,
                                      int gate_pw) {
  thor_attn_d8::split_merge_impl<true, thor_attn_d8::GR8>(PO, PM, PL, nullptr, rows, H, n_full, g_groups, split_s,
                                                          GATE_P, gate_pw, X_Q, X_SF, row_off);
}

extern "C" __global__ void __launch_bounds__(64)
    tf_thor_kv4_dequant_range(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                              __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0, int HK) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_range_impl<false>(KC, VC, K_OUT, V_OUT, t0, HK);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(64)
    tf_thor_kv4_dequant_range_paged(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                    __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0,
                                    int HK, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_range_impl<true>(KC, VC, K_OUT, V_OUT, t0, HK, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_hk(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                           __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0, int count,
                           int HK, int tok_stride) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_hk_impl<false>(KC, VC, K_OUT, V_OUT, t0, count, HK, tok_stride);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_hk_paged(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                 __nv_bfloat16* __restrict__ K_OUT, __nv_bfloat16* __restrict__ V_OUT, int t0,
                                 int count, int HK, int tok_stride, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_hk_impl<true>(KC, VC, K_OUT, V_OUT, t0, count, HK, tok_stride, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_qk_fp8(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                               unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                               __nv_bfloat16* __restrict__ V_BF16, int t0, int count, int HK, int tok_stride) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_qk_fp8_impl<false>(KC, VC, K_FP8, K_SC, V_BF16, t0, count, HK, tok_stride);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_qk_fp8_paged(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                     unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                                     __nv_bfloat16* __restrict__ V_BF16, int t0, int count, int HK, int tok_stride,
                                     thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_qk_fp8_impl<true>(KC, VC, K_FP8, K_SC, V_BF16, t0, count, HK, tok_stride, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_k_fp8(const unsigned char* __restrict__ KC, unsigned char* __restrict__ K_FP8,
                              float* __restrict__ K_SC, int t0, int count, int HK, int tok_stride) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_k_fp8_impl<false>(KC, K_FP8, K_SC, t0, count, HK, tok_stride);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_k_fp8_paged(const unsigned char* __restrict__ KC, unsigned char* __restrict__ K_FP8,
                                    float* __restrict__ K_SC, int t0, int count, int HK, int tok_stride,
                                    thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_k_fp8_impl<true>(KC, K_FP8, K_SC, t0, count, HK, tok_stride, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_v_pcv_amax(const unsigned char* __restrict__ VC, unsigned int* __restrict__ V_AMAX_U32, int lim,
                           int HK) {
#if TF_TA_TC
  thor_attn_d8::kv4_v_pcv_amax_impl<false>(VC, V_AMAX_U32, lim, HK);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_v_pcv_amax_paged(const unsigned char* __restrict__ VC, unsigned int* __restrict__ V_AMAX_U32, int lim,
                                 int HK, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_v_pcv_amax_impl<true>(VC, V_AMAX_U32, lim, HK, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_v_pcv_quant(const unsigned char* __restrict__ VC, const unsigned int* __restrict__ V_AMAX_U32,
                            unsigned char* __restrict__ V_FP8, float* __restrict__ V_PCV_SC, int lim, int HK,
                            int tok_stride) {
#if TF_TA_TC
  thor_attn_d8::kv4_v_pcv_quant_impl<false>(VC, V_AMAX_U32, V_FP8, V_PCV_SC, lim, HK, tok_stride);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_v_pcv_quant_paged(const unsigned char* __restrict__ VC, const unsigned int* __restrict__ V_AMAX_U32,
                                  unsigned char* __restrict__ V_FP8, float* __restrict__ V_PCV_SC, int lim, int HK,
                                  int tok_stride, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_v_pcv_quant_impl<true>(VC, V_AMAX_U32, V_FP8, V_PCV_SC, lim, HK, tok_stride, pg);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_hv_fp8_contig(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                      unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                                      unsigned char* __restrict__ V_FP8, float* __restrict__ V_SC, int t0, int count,
                                      int HK, int tok_stride) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_hv_fp8_impl<false>(KC, VC, K_FP8, K_SC, V_FP8, V_SC, t0, count, HK, tok_stride);
#else
  __trap();
#endif
}

extern "C" __global__ void __launch_bounds__(256)
    tf_thor_kv4_dequant_hv_fp8_paged(const unsigned char* __restrict__ KC, const unsigned char* __restrict__ VC,
                                     unsigned char* __restrict__ K_FP8, float* __restrict__ K_SC,
                                     unsigned char* __restrict__ V_FP8, float* __restrict__ V_SC, int t0, int count,
                                     int HK, int tok_stride, thor_attn_d8::Pg pg) {
#if TF_TA_TC
  thor_attn_d8::kv4_dequant_hv_fp8_impl<true>(KC, VC, K_FP8, K_SC, V_FP8, V_SC, t0, count, HK, tok_stride, pg);
#else
  __trap();
#endif
}
