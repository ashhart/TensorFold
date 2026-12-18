// Shared constants and ABI structs for NemoChonk 3-Householder Gated Delta Product kernels.
#pragma once
#include "nc_common.h"
constant constexpr uint H_NUM = 24;
constant constexpr uint DK = 128;
constant constexpr uint DV = 64;
constant constexpr uint NH = 3;
constant constexpr uint TAPS = 4;
constant constexpr uint HEAD_CH = DK + NH * DK + NH * DV; // 704
constant constexpr uint Q_OFF = 0;
constant constexpr uint K_OFF = H_NUM * DK;               // 3072
constant constexpr uint V_OFF = K_OFF + H_NUM * NH * DK;  // 12288
constant constexpr uint G_OFF = V_OFF + H_NUM * NH * DV;  // 16896
constant constexpr uint D_OFF = G_OFF + H_NUM * DV;       // 18432 (decay [24])
constant constexpr uint B_OFF = D_OFF + H_NUM;            // 18456 (beta [72])
constant constexpr uint QKVG_STRIDE = B_OFF + H_NUM * NH; // 18528
constant constexpr uint SEG_COMMIT = 1;
constant constexpr float Q_SCALE = 0.08838834764831845f;  // 128^-0.5

struct GdpSeg {
  uint first;
  uint rows;
  uint kept;
  uint flags;
  uint slot;
};

struct GdpArgs {
  uint log_rows;
  float eps;
};

struct GdpState {
  device float* S;      // [slots, 24, 64, 128]
  device bfloat* conv;  // [slots, 24, 3, 704]
  device float* log_g;  // [slots, log_rows, 24]
  device float* log_k;  // [slots, log_rows, 24, 3, 128]
  device float* log_u;  // [slots, log_rows, 24, 3, 64]
  device bfloat* log_x; // [slots, log_rows, 24, 704]
};

struct GdpWeights {
  device const bfloat* conv_q; // [3072, 4]
  device const bfloat* conv_k; // [9216, 4]
  device const bfloat* conv_v; // [4608, 4]
  device const bfloat* A_log;  // [24]
  device const bfloat* dt_bias;// [24]
  device const bfloat* o_norm; // [1536]
};

struct GdpChunkArgs {
  uint rows;
  uint nc;
  uint slot;
  float eps;
  ulong off_q;
  ulong off_k;
  ulong off_v;
  ulong off_w;
  ulong off_u;
  ulong off_kdt;
  ulong off_m;
  ulong off_lg;
  ulong off_bt;
  ulong off_gend;
};
