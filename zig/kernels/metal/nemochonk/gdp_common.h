// Shared constants and ABI structs for NemoChonk 3-Householder Gated Delta Product kernels.
#pragma once
#include "nc_common.h"
constant constexpr uint DK = 128;
constant constexpr uint DV = 64;
constant constexpr uint NH = 3;
constant constexpr uint TAPS = 4;
constant constexpr uint HEAD_CH = DK + NH * DK + NH * DV; // 704
constant constexpr uint Q_OFF = 0;
constant constexpr uint SEG_COMMIT = 1;
constant constexpr float Q_SCALE = 0.08838834764831845f;  // 128^-0.5

#define H_NUM (a.h_num)
#define K_OFF (a.h_num * DK)
#define V_OFF (a.h_num * (DK + NH * DK))
#define G_OFF (a.h_num * (DK + NH * DK + NH * DV))
#define D_OFF (a.h_num * (DK + NH * DK + NH * DV + DV))
#define B_OFF (a.h_num * (DK + NH * DK + NH * DV + DV + 1u))
#define QKVG_STRIDE (a.h_num * (DK + NH * DK + NH * DV + DV + 1u + NH))

inline float nc_gdp_log_decay(float neg_A, float d_val, float dt_b, float lb) {
  return max(neg_A * nc_softplus(d_val + dt_b), lb);
}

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
  uint h_num;
  float decay_lower_bound;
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
  uint h_num;
  float decay_lower_bound;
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


inline void nc_load_conv_taps(device const bfloat* cwp, thread float4& t0, thread float4& t1, thread float4& t2, thread float4& t3) {
  const float4 c0 = nc_load_bf16x4(cwp + 0u), c1 = nc_load_bf16x4(cwp + 4u);
  const float4 c2 = nc_load_bf16x4(cwp + 8u), c3 = nc_load_bf16x4(cwp + 12u);
  t0 = float4(c0.x, c1.x, c2.x, c3.x); t1 = float4(c0.y, c1.y, c2.y, c3.y);
  t2 = float4(c0.z, c1.z, c2.z, c3.z); t3 = float4(c0.w, c1.w, c2.w, c3.w);
}
