// Shared dense projection argument structs for exact native BF16 NemoChonk kernels.
#pragma once
#include "nc_common.h"

struct DenseArgs {
  uint K;
  uint N;
  uint rows;
  uint x_stride;
  uint y_stride;
  float clamp_scale;
};

struct GateDownArgs {
  uint K;
  uint N_gate;
  uint N_down;
  uint rows;
};
