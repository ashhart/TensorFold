#pragma once
// NemoChonk Gated Delta Product (num_householder = 3, 24 heads, K=128, V=64, conv=4) on CUDA SM12.1. Paths: 1.
#include "nc_common.cuh"

static constexpr uint32_t DK = 128;
static constexpr uint32_t DV = 64;
static constexpr uint32_t NH = 3;
static constexpr uint32_t TAPS = 4;
static constexpr uint32_t HEAD_CH = DK + NH * DK + NH * DV; // 704
static constexpr uint32_t Q_OFF = 0;
static constexpr uint32_t SEG_COMMIT = 1;
static constexpr uint32_t SEG_TREE = 2;
static constexpr float Q_SCALE = 0.08838834764831845f;      // 128^-0.5

#define H_NUM (a.h_num)
#define K_OFF (a.h_num * DK)
#define V_OFF (a.h_num * (DK + NH * DK))
#define G_OFF (a.h_num * (DK + NH * DK + NH * DV))
#define D_OFF (a.h_num * (DK + NH * DK + NH * DV + DV))
#define B_OFF (a.h_num * (DK + NH * DK + NH * DV + DV + 1u))
#define QKVG_STRIDE (a.h_num * (DK + NH * DK + NH * DV + DV + 1u + NH))

static constexpr uint32_t C_TOK = 21u;
static constexpr uint32_t C_STEP = 64u;
static constexpr uint32_t C_QT = 32u;

struct GdpSeg {
  uint32_t first;
  uint32_t rows;
  uint32_t kept;
  uint32_t flags;
  uint32_t slot;
  uint32_t pad;
  uint64_t keep_path;
  uint64_t parent_nibbles;
  uint64_t save_nibbles;
};

struct GdpArgs {
  uint32_t log_rows;
  float eps;
  uint32_t h_num;
};

struct GdpState {
  float* S;               // [slots, 24, 64, 128]
  __nv_bfloat16* conv;    // [slots, 24, 3, 704]
  float* log_g;           // [slots, log_rows, 24]
  float* log_k;           // [slots, log_rows, 24, 3, 128]
  float* log_u;           // [slots, log_rows, 24, 3, 64]
  __nv_bfloat16* log_x;   // [slots, log_rows, 24, 704]
  float* tree_S;          // [15, 24, 64, 128] (reuses gdp_chunk_scr)
  __nv_bfloat16* tree_conv; // [15, 24, 3, 704] (reuses gdp_chunk_scr)
};

struct GdpWeights {
  const __nv_bfloat16* conv_q; // [3072, 4]
  const __nv_bfloat16* conv_k; // [9216, 4]
  const __nv_bfloat16* conv_v; // [4608, 4]
  const __nv_bfloat16* A_log;  // [24]
  const __nv_bfloat16* dt_bias;// [24]
  const __nv_bfloat16* o_norm; // [1536]
};

struct GdpChunkArgs {
  uint32_t rows;
  uint32_t nc;
  uint32_t slot;
  float eps;
  uint32_t h_num;
  uint64_t off_q;
  uint64_t off_k;
  uint64_t off_v;
  uint64_t off_w;
  uint64_t off_u;
  uint64_t off_kdt;
  uint64_t off_m;
  uint64_t off_lg;
  uint64_t off_bt;
  uint64_t off_gend;
};



// Helper: pack 2 bfloat16 from two float values into a uint32_t.
__device__ __forceinline__ uint32_t nc_pack_bf2(float a, float b) {
  const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ uint32_t nc_pack_bf2_raw(__nv_bfloat16 a, __nv_bfloat16 b) {
  const __nv_bfloat162 v = __halves2bfloat162(a, b);
  return *reinterpret_cast<const uint32_t*>(&v);
}

// Kernel 4B: Parallel WY prep per (head, chunk) using Blackwell Tensor Core MMA m16n8k16! Grid: (24, nc, 1), Block
